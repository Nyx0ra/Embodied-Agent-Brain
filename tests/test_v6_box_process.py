"""Task 05 landing process tests using the real offline V6 action adapters."""

from copy import deepcopy
import json

import pytest

pytest.importorskip("sgtp.v6.long_task.host")

from scene_memory import v6_runtime as runtime
from scene_memory.v6_box_process import prepare, requires
from scene_memory.v6_log import GOALS
from scripts.fixture_619_box_process import attach
from scripts.fixture_619_modules import placement_policy, profile, sample


COMMAND = "把碗放回架子，将大箱搬到地垫，把蓝杯放在棕色桌中央，白杯不动。"
PLAN = dict(task_id="t", execution_authorized=False,
            contract=dict(profile="d3-619-rehearsal-v1", protected=["white_cup"]),
            nodes=[dict(key=k, skills=list(v), depends_on=d) for (k, v), d in
                   zip(GOALS["05"].items(), [None, ["shelf"], ["box"]])])


@pytest.fixture
def landing(tmp_path):
    folder = tmp_path / "owner"
    owner = profile()
    state = runtime.start(folder, PLAN, COMMAND, module_profile=owner, policy=placement_policy())
    for _ in range(5):
        state = runtime.submit(folder, expect=state["head"], **sample(state))
    with runtime._db(folder) as db:
        port, _, _, _ = runtime._restore(db, state["head"])
    packet = state["packet"]
    data = sample(state)
    assert attach(packet, data) == data
    packet = dict(packet, attachments=[*packet["attachments"], "process"])
    return port, port.run.state["pending"], attach(packet, data), owner


def test_same_call_process_and_reversed_delivery_are_valid(landing):
    port, pending, data, owner = landing
    assert requires(pending) and not requires(dict(pending, kind="observe"))
    checkpoint = port.checkpoint()
    supplied = deepcopy(data)
    view, diagnostic = prepare(port, pending, **data, profile=owner)
    assert data == supplied and port.checkpoint() == checkpoint
    assert view == data["view"] and view is not data["view"]
    assert diagnostic["call_id"] == "t.005" and diagnostic["observation_call_id"] == "t.006"
    assert diagnostic["end_s"] == 600.1
    assert len(set(diagnostic["source_refs"])) == 6
    assert diagnostic["feedback_refs"]["receiver_accepted"] == "fixture-t.005-receiver_accepted"
    assert json.loads(json.dumps(diagnostic)) == diagnostic
    data["process"]["events"].reverse()
    _, reversed_delivery = prepare(port, pending, **data, profile=owner)
    assert reversed_delivery["source_refs"] == diagnostic["source_refs"]
    assert reversed_delivery["events"] == diagnostic["events"]


@pytest.mark.parametrize("phase,field,value,reason", [
    ("lift", "run_id", "another-run", "foreign"),
    ("lift", "action_id", "another-action", "foreign"),
    ("lift", "native_call_id", "another-native", "foreign"),
    ("lift", "box_id", "another-box", "foreign"),
    ("lift", "mat_id", "another-mat", "foreign"),
    ("lift", "before", "previous-frame", "foreign"),
    ("lift", "after", "another-result", "foreign"),
    ("lift", "verified", False, "unverified"),
    ("lift", "source_ref", "fixture-t.005-grasp", "duplicate"),
    ("lift", "source_ref", "sensor-4", "duplicate"),
    ("lift", "clock_id", "unregistered", "clock"),
    ("lift", "interval_s", [500.5, 500.6], "carry window"),
    ("continuous_two_hand_hold", "interval_s", [501.16, 502.26], "carry window"),
    ("contact", "interval_s", [501.8, 501.9], "carry window"),
    ("stable", "interval_s", [503.04, 503.05], "reversed or overlapping"),
    ("release", "interval_s", [502.8, 502.9], "matched execution window"),
    ("withdraw", "interval_s", [504.3, 504.4], "matched execution window"),
])
def test_reject_unlinked_or_causally_inadequate_process(landing, phase, field, value, reason):
    port, pending, data, owner = landing
    checkpoint = port.checkpoint()
    event = next(r for r in data["process"]["events"] if r["kind"] == phase)
    event[field] = value
    with pytest.raises(ValueError, match=reason):
        prepare(port, pending, **data, profile=owner)
    assert port.checkpoint() == checkpoint


def test_missing_phase_can_be_supplied_on_original_request(landing):
    port, pending, data, owner = landing
    event = data["process"]["events"].pop()
    with pytest.raises(ValueError, match="missing independent box process"):
        prepare(port, pending, **data, profile=owner)
    data["process"]["events"].append(event)
    assert prepare(port, pending, **data, profile=owner)[1]["observation_call_id"] == pending["call_id"]


def test_final_observation_requires_mat_handoff_and_preserves_negative_facts(landing):
    port, pending, data, owner = landing
    view = data["view"]
    view["interval_s"] = [507.8, 507.9]
    with pytest.raises(ValueError, match="final image"):
        prepare(port, pending, **data, profile=owner)
    view["interval_s"] = [600, 600.1]
    del view["observed"]["inside_mat"]
    with pytest.raises(ValueError, match="independent final"):
        prepare(port, pending, **data, profile=owner)
    view["observed"]["inside_mat"] = False
    assert prepare(port, pending, **data, profile=owner)[0]["observed"]["inside_mat"] is False


def test_alignment_uncertainty_cannot_increase_guaranteed_hold(landing):
    port, pending, data, owner = landing
    owner["alignment"] = dict(frames={}, clocks={"observer": dict(target_clock_id=owner["clock_id"],
        source_ref="clock-registration", valid_source_s=[1, 900], offset_s=0., uncertainty_s=.05)})
    hold = data["process"]["events"][-1]
    hold.update(clock_id="observer", interval_s=[501.07, 502.28])
    with pytest.raises(ValueError, match="carry window"):
        prepare(port, pending, **data, profile=owner)


@pytest.mark.parametrize("inside_mat", [True, False])
def test_owner_process_gate_rejects_incomplete_receipt_then_accepts_original_call(tmp_path, inside_mat):
    folder = tmp_path / "owner"
    owner = dict(profile(), require_process=True)
    state = runtime.start(folder, PLAN, COMMAND, module_profile=owner, policy=placement_policy())
    for _ in range(5):
        state = runtime.submit(folder, expect=state["head"], **sample(state))
    packet = state["packet"]
    assert "process" in packet["attachments"] and state["verified"] == ["t.002"]
    data = sample(state)
    with pytest.raises(ValueError, match="missing independent process"):
        runtime.submit(folder, expect=state["head"], **data)
    assert runtime.status(folder)["head"] == state["head"]
    data["view"]["observed"]["inside_mat"] = inside_mat
    completed = runtime.submit(folder, expect=state["head"], **attach(packet, data))
    assert ("t.005" in completed["verified"]) is inside_mat
    assert not completed["physical_result_verified"]
