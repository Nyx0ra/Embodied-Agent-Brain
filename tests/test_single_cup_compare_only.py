"""02-A assisted comparison consumes fresh host observations and cannot open a trial."""
from copy import deepcopy
import json

import pytest

from scene_memory.fixed_guard import FixedGuard
from scene_memory.single_cup_host import compare_fixed_cup
from scripts.field619 import fixed_run
from test_fixed_run import installed, transfer_case, recorder, snapshot, fake


def _case(installed, slots=("center", "center"), *, side="left", purpose="observe"):
    root, ports, _ = installed
    sample = dict(table="A", noun="cup", operator="operator-a", side=side, source="operator_visual_review",
                  image_sha256="a"*64)
    original = ports["inventory_for_frame"]

    def inventory(jpeg, data):
        cup = dict(noun="cup", reviewed_table="B", operator="operator-a", review_source="operator_visual_review",
                   participant_slot=slots[data["scene_version"] - 1])
        return dict(original(jpeg, data), objects={"current": cup})

    def blocked(*_):
        pytest.fail("comparison must never claim the station or contact the skill")

    blocked.request = dict(ref=ports["run_id"], operator="operator-a", purpose=purpose)
    guard = FixedGuard(reservation=blocked, managed=blocked, sender=(11, 1, 11),
                       listener=(11, 1, 11), journal=root.resolve(), stream_pair=blocked)
    ports.update(inventory_for_frame=inventory, noun="cup", station_exclusion=guard)
    return root, ports, sample


@pytest.mark.parametrize("side,slot,reason", [
    ("left", "left", "same_side"), ("right", "left", "outside_single_step"),
    ("right", "center", "needs_transfer"), ("left", "center", "needs_transfer")])
def test_decision_without_a_trial_or_click(installed, side, slot, reason):
    root, ports, sample = _case(installed, (slot, slot), side=side)
    run = fixed_run.open_fixed_run(root, enabled=True, cup_sample=sample, **ports)
    assert run.request_approval(comparison_only=True) is None
    assert run.stage == "comparison_only" and run.comparison["reason"] == reason
    assert run.comparison["message"] and not run.comparison["execution_authorized"]
    assert run.comparison["sample_side"] == side and not run.comparison["sent"]
    state = json.loads(run.checkpoint.read_text())["state"]
    assert state["pending"] is None and len(state["observations"]) == 2
    assert [c["skill"] for c in state["calls"].values()] == ["observe", "cup_context"] * 2
    assert not run.adapter.trial and ports["lease"].owner is None and not list(root.glob("transfer-*"))
    with pytest.raises(ValueError, match="no_fixed_approval_pending"):
        run.approve("invented", True, operator="operator-a")
    with pytest.raises(ValueError, match="already_started"):
        run.request_approval()


def test_changed_cup_and_unmanaged_window_are_rejected(installed):
    root, ports, sample = _case(installed, ("center", "left"))
    run = fixed_run.open_fixed_run(root, enabled=True, cup_sample=sample, **ports)
    with pytest.raises(ValueError, match="cup_slot_changed"):
        run.request_approval(comparison_only=True)
    assert not run.adapter.trial and run.stage == "stopped"
    ports.pop("station_exclusion")
    other = root / "other"
    other.mkdir()
    run = fixed_run.open_fixed_run(other, enabled=True, cup_sample=sample, **ports)
    with pytest.raises(ValueError, match="managed_cup_observation_required"):
        run.request_approval(comparison_only=True)
    assert run.session.state["observations"] == []


@pytest.mark.parametrize("side", ["left", "right"])
def test_separate_transfer_requires_current_goal_and_both_center_views(installed, side):
    root, ports, goal = _case(installed, side=side, purpose="transfer")
    with pytest.raises(ValueError, match="separate_cup_transfer_required"):
        fixed_run.open_fixed_run(root, enabled=True, cup_sample=goal, cup_goal=goal, **ports)
    run = fixed_run.open_fixed_run(root, enabled=True, cup_goal=goal, **ports)
    pending = run.request_approval()
    assert pending["skill"] == "fixed_transfer" and run.cup_destination() == side
    assert run.adapter.trial is None and not ports["lease"].owner
    views = deepcopy(run.session.state["observations"])
    views[1]["data"]["image_sha256"] = views[0]["data"]["image_sha256"]
    with pytest.raises(ValueError, match="cup_view_not_advanced"):
        compare_fixed_cup(goal, views, run_id=ports["run_id"])
    run.session.state["observations"][0]["data"]["objects"]["current"]["participant_slot"] = "right"
    with pytest.raises(ValueError, match="cup_slot_changed"):
        run.approve(pending["approval_id"], True, operator="operator-a")
    assert not run.adapter.trial and ports["lease"].owner is None


def test_transfer_rejects_noncenter_before_prompt_and_cannot_upgrade_observation(installed):
    root, ports, goal = _case(installed, ("left", "left"))
    with pytest.raises(ValueError, match="separate_cup_transfer_required"):
        fixed_run.open_fixed_run(root, enabled=True, cup_goal=goal, **ports)
    ports["station_exclusion"].managed.request["purpose"] = "transfer"
    run = fixed_run.open_fixed_run(root, enabled=True, cup_goal=goal, **ports)
    with pytest.raises(ValueError, match="centered_cup_required"):
        run.request_approval()
    assert run.stage == "stopped" and not run.adapter.trial


def test_real_console_requires_two_b_reviews_and_the_confirmed_goal(installed, monkeypatch):
    from scripts.field619 import fixed_viewer

    root, ports, goal = _case(installed, purpose="transfer")
    reviews = []

    def review(raw, *, title, notice, options, sample):
        assert "REAL" in title and "桌 B" in notice and not sample
        assert list(dict(options)) == ["left", "center", "right"]
        reviews.append(raw)
        return "center"

    monkeypatch.setattr(fixed_viewer, "review", review)
    monkeypatch.setattr(fixed_run, "FieldCamera", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="separate_cup_review_required"):
        fixed_run.console_observers(root, ports["run_id"], "cup", "operator-a", cup_goal=goal)
    with pytest.raises(ValueError, match="separate_cup_review_required"):
        fixed_run.console_observers(root, ports["run_id"], "cup", "other", cup_goal=goal, physical_submission=True)
    _, ports["inventory_for_frame"] = fixed_run.console_observers(
        root, ports["run_id"], "cup", "operator-a", cup_goal=goal, physical_submission=True)
    for i in (1, 2):
        (root / f"view{i}").mkdir()
    run = fixed_run.open_fixed_run(root, enabled=True, cup_goal=goal, **ports)
    pending = run.request_approval()
    assert len(reviews) == 2 and reviews[0] != reviews[1] and run.cup_destination() == "left"
    run._cup_goal["side"] = "right"
    with pytest.raises(ValueError, match="cup_goal_changed"):
        run.approve(pending["approval_id"], True, operator="operator-a")
    assert not run.adapter.trial and not ports["lease"].owner


def test_changed_reference_after_registration_yields_no_decision(installed):
    root, ports, sample = _case(installed)
    run = fixed_run.open_fixed_run(root, enabled=True, cup_sample=sample, **ports)
    run.sample["side"] = "right"
    with pytest.raises(ValueError, match="cup_context_changed"):
        run.request_approval(comparison_only=True)
    assert run.comparison is None and not run.adapter.trial
