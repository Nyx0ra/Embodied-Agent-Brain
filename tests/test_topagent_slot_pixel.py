"""Reconcile generated 02 annotations with the retained fixed-trial protocol only."""
from copy import deepcopy

import pytest

from scene_memory.topagent_native_slot import SLOT_MEASUREMENT
from scene_memory.topagent_slot_pixel import review_fixed_slot_transfer
from scene_memory.topagent_table_story import review_table
from scene_memory.v6_log import digest
import test_fixed_transfer as fixed
from test_fixed_transfer import PARENT, fake, recorder, snapshot, transfer_case
from test_topagent_table_story import table_rows


@pytest.fixture
def trial(transfer_case, monkeypatch):
    pytest.importorskip("agent_v1")
    make, sensor = transfer_case
    transfer = make(PARENT, method="rim")
    select, original = fixed.fixed_session.probe._live, fixed.register_action

    def select_pixel(action, **kwargs):
        pair, click = select(action, **kwargs)
        if action == "place":
            click.update(x=340, bbox_xyxy=[325, 160, 368, 220])
        return pair, click

    monkeypatch.setattr(fixed.fixed_session.probe, "_live", select_pixel)
    monkeypatch.setattr(fixed, "register_action", lambda t, action: original(t, action, noun="cup"))
    fixed._finish(transfer, sensor)
    result = transfer.summary()
    assert result["status"] == "needs_independent_review", result
    rows = table_rows()[:2]
    rows[1]["observation_id"] = result["approval"]["observation_id"]
    rows[1]["data"].update({k: PARENT[k] for k in ("run_id", "task_id", "scene_version")})
    proposal = review_table(rows)
    note = dict(result["review_template"], reviewer="witness", review_ref="video",
                recorded_ns=result["observations"][-1]["received_ns"] + 1_000_000_000)
    note["checks"] = dict.fromkeys(note["checks"], True)
    review = dict(source_kind="visual_review", reviewer="witness", independent_of_executor=True,
                  approval_id=result["approval"]["approval_id"], proposal_sha256=digest(proposal),
                  parent=deepcopy(result["parent"]), outcome=note, views=[],
                  **{k: proposal[k] for k in ("station", "table_instance_id", *SLOT_MEASUREMENT)})
    target, _, other = [b[0] if b else None for b in proposal["slot_bindings"]]
    for i, frame in enumerate(result["observations"]):
        link = {k: frame[k] for k in ("observation_id", "web_frame_id", "camera_session",
                                     "after_call_id", "image_sha256", "depth_sha256")}
        review["views"].append(dict(
            link, observation_call_id=frame["call_id"], review_ref=f"view-{i}", fully_visible=True,
            protected_stationary=True, held_instance_id=target if i == 1 else None,
            slot_instances=[target if i == 0 else None, target if i == 2 else None, other],
            slot_regions_xyxy=[[210, 150, 300, 240], [310, 150, 385, 240], [400, 150, 480, 240]]))
    return dict(folder=transfer.folder, proposal=proposal, review=review)


def test_original_two_pixels_and_three_views_do_not_substitute_for_the_side_plan(trial):
    result = review_fixed_slot_transfer(**trial)
    assert result["pixels_match"] and result["signed_offset_m"] == -.08, result
    assert len(set(result["child_calls"])) == 2
    assert not result["final_plan_verified"] and not result["confirmed"]
    assert not result["execution_authorized"] and not result["sent"]
    assert result["decision"] == "report"


@pytest.mark.parametrize("fault", ["landing", "overlap", "foreign", "protected", "held", "axis"])
def test_wrong_slot_or_identity_preserves_a_blocked_fixed_record(trial, fault):
    review = trial["review"]
    before, held, after = review["views"]
    if fault == "landing":
        held["slot_regions_xyxy"][1] = [310, 150, 340, 240]
    elif fault == "overlap":
        before["slot_regions_xyxy"][2] = before["slot_regions_xyxy"][0]
    elif fault == "foreign":
        after["web_frame_id"] = before["web_frame_id"]
    elif fault == "protected":
        after["slot_instances"][2] = "same-colour-substitute"
    elif fault == "held":
        held["held_instance_id"] = None
    else:
        review["slot_axis_m"] = [-.08, 0., .08]
    result = review_fixed_slot_transfer(**trial)
    assert result["decision"] == "pause" and not result["pixels_match"]
    assert not result["retry_allowed"] and not result["physical_result_verified"]
