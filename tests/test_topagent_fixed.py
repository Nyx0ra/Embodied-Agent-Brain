"""Native approvals and the closed handoff. No controller, device or motion."""
from collections import deque
from copy import deepcopy
import json

import pytest

from scene_memory import fixed_trial as fx
from scene_memory.dexhand_camera import capture_dexhand_frame
from scene_memory.topagent_fixed import inspect_fixed_host
from scene_memory.topagent_entry import client_for
from scripts.field619 import fixed_host as field
from test_fixed_transfer import (_BASE, _operator, fake, recorder, register_action, snapshot, transfer_case)
from test_fixed_trial import _wire_depth


def preflight_frames(sensor):
    """Feed the same DexHand stream that will later provide the selected views."""
    def frame(ctx):
        i = len(ctx.observations)
        sensor.responses[:0] = [_wire_depth(j) for j in (i, i + 1)]
        sensor.clock = 30.15 + .1 * i
        meta, jpeg = capture_dexhand_frame("/offline/.camera.sock")
        sensor.clock = 30.45
        return dict(meta, run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                    after_call_id=None, map_version="local"), jpeg
    return frame


@pytest.fixture
def approved(transfer_case, tmp_path, monkeypatch):
    pytest.importorskip("agent_v1.external")
    from agent_v1.external import ControllerLease
    from agent_v1.orchestrator import Limits

    make, sensor = transfer_case

    frame = preflight_frames(sensor)

    def inventory(jpeg, data):
        return dict(data, robot_station="table", held=None, inventory_scope="semantic_2d_only",
                    objects={"item": dict(noun="bowl", color="pink")})

    def station(root, *, parent, hand, method, operator):
        assert root == tmp_path and hand == "right" and method == "auto"
        return make(parent, operator, method=method)

    monkeypatch.setattr(field, "open_transfer", station)
    adapter = field.fixed_host(tmp_path, frame_for=frame, inventory_for_frame=inventory, hand="right",
                               method="auto", lease=ControllerLease(), active_controllers=list)
    turns = deque([("observe", {}), ("bind_object", {"target_label": "bowl"}),
                   ("decompose", dict(goals=[dict(id="g", goal="Move the bowl")])),
                   ("bind_skills", dict(steps=[dict(id="s", goal="g", skill="fixed_transfer",
                                                   args=dict(object_id="item"))])),
                   ("fixed_transfer", dict(step_id="s", object_id="item"))])
    host = adapter.start("Move the bowl", client=client_for(turns), run_id="run",
                         task_id="fixed", scene_version=0, limits=Limits(max_calls=24, max_turns=25))
    host.run(len(turns))
    assert host.status == "waiting_approval" and not adapter.trial, host.audit[-1]["result"]
    adapter.approve(host.pending["approval_id"], True, operator="operator-a")
    assert host.status == "waiting_external" and adapter.trial, host.audit[-4:]
    return adapter, host, adapter.trial, sensor


def test_native_fixed_boundary_not_dispatched_or_resumable(approved, tmp_path, record_property):
    adapter, host, trial, _ = approved
    op = dict(_operator("grasp"), **trial.child("grasp"), activity="idle")
    op.pop("observed_monotonic_s")
    registration = field.record_selection(adapter, action="grasp", operator_record=op, review_ref="review-grasp")
    assert not registration["sent"] and registration["status"] == "recorded"
    out = adapter.before_submit(selection_ref="review-grasp")
    assert out["sent"] is False and out["status"] == "submission_boundary"
    assert out["parent"]["call_id"] == host.pending["call_id"] != out["request"]["call_id"]
    assert adapter.approval["observation_id"] == host.state["observations"][-1]["observation_id"]
    report = inspect_fixed_host(host.checkpoint(), tmp_path)
    assert report["query_only"] and not report["resume_allowed"]
    assert report["query"]["invocation_ref"] == out["invocation_ref"]
    record_property("fixed_unsent", json.dumps(dict(parent=out["parent"], native_args=out["native_args"],
                    request=out["request"], invocation_ref=out["invocation_ref"], sent=False)))


def test_native_fixed_requires_verified_handback_and_never_credits_a_manual_review(approved, tmp_path,
                                                                                 record_property):
    from agent_v1.orchestrator import CorrelationError

    adapter, host, trial, sensor = approved
    key = adapter.lease.owner
    parent = trial.parent
    boundaries = []
    for action in ("grasp", "place"):
        operator = dict(_operator(action), **trial.child(action), activity="idle")
        operator.pop("observed_monotonic_s")
        if action == "place":
            operator.update(holding_after_call_id=trial.child("grasp")["call_id"], holding_ref="witness-held")
        field.record_selection(adapter, action=action, operator_record=operator, review_ref="review-" + action)
        packet = adapter.before_submit(selection_ref="review-" + action)
        assert not packet["sent"]
        boundaries.append({k: packet[k] for k in ("native_args", "request", "invocation_ref", "sent")})
        req = packet["request"]
        # Independent fixtures stand in for sender records and service replies.
        trial.dispatched(req, invocation_ref=packet["invocation_ref"], native_args=packet["native_args"],
                         sent_ns=fx.time_ns(), sent_s=sensor.clock, clock_id=trial.meta["clock_id"])
        row = dict(status="completed", action=action, hand="right", frame=req["frame"],
                   finished=True, verified=False, completed_hands=["right"])
        if action == "place":
            row.update(estimated_depth=False, estimated_object=False)
        sensor.clock = 31.19 if action == "grasp" else 32.19
        trial.reply(req, invocation_ref=packet["invocation_ref"], exit_code=0, stdout=json.dumps(row).encode())
        with pytest.raises(CorrelationError):
            host.deliver(dict(run_id=host.run_id, task_id=host.task_id, call_id=parent["call_id"],
                              scene_version=parent["scene_version"], result=dict(status="ok",
                              data=dict(control_returned=True))))
        assert adapter.lease.owner == key and host.pending["call_id"] == parent["call_id"]
    sensor.clock = 33.19
    trial.handoff(dict(_operator("place", True), **trial.child("place"),
                       activity="idle", observed_monotonic_s=33.16))
    trial.observe(trial.observation_call(3))
    review = deepcopy(trial.summary()["review_template"])
    review.update(reviewer="witness", review_ref="outside-camera", recorded_ns=_BASE+4_000_000_000,
                  checks=dict.fromkeys(review["checks"], True))
    adapter.return_control(review=review)
    assert adapter.lease.owner is None
    assert host.state["verified_actions"] == [] and host.status != "completed"
    assert host.state["observations"][-1]["target_call_id"] == parent["call_id"]
    assert host.state["observations"][-1]["data"]["fixed_view"]["after_call_id"] == trial.child("place")["call_id"]
    assert next(e for e in reversed(host.audit) if e["event"] == "verification")["reason"] == "manual_consistent"
    audit = inspect_fixed_host(host.checkpoint(), tmp_path)
    record_property("fixed_controlled_cycle", json.dumps(dict(
        parent=parent, children=boundaries, observations=audit["observations"], sent=False,
        input="controlled_sender_and_reply_fixtures", physical_verified=False, host_verified=False,
        review=audit["status"])))
    assert audit["control_returned"] is True and audit["status"] == "manual_consistent"
    assert audit["host_return_recorded"] and not audit["resume_allowed"]
    path = trial.folder / "host-return.json"
    stored = json.loads(path.read_bytes())
    stored["envelope"]["result"]["data"]["evidence_sha256"] = "0"*64
    path.write_text(json.dumps(stored), encoding="utf-8")
    assert inspect_fixed_host(host.checkpoint(), tmp_path)["reason"] == "changed_fixed_return"


def test_mismatched_selection_never_yields_an_executable_request(approved):
    adapter, host, trial, _ = approved
    register_action(trial, "grasp", noun="cup")
    with pytest.raises(ValueError, match="different_fixed_selection"):
        adapter.before_submit(selection_ref="review-grasp")
    assert trial.stage == "paused" and host.pending and adapter.lease.owner is not None


def test_changed_original_approval_blocks_the_last_boundary(approved):
    adapter, host, trial, _ = approved
    register_action(trial, "grasp")
    (trial.folder / "host-approval.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="changed_fixed_host_context"):
        adapter.before_submit(selection_ref="review-grasp")
    assert trial.stage == "paused" and host.pending and adapter.lease.owner is not None


def test_changed_owner_while_reading_bridge_blocks_the_last_boundary(approved):
    adapter, host, trial, _ = approved
    register_action(trial, "grasp")
    read = trial.ownership_reader

    def changed(window):
        packet = read(window)
        adapter.active_controllers = lambda: ["other"]
        return packet

    trial.ownership_reader = changed
    with pytest.raises(ValueError, match="host_ownership_unconfirmed"):
        adapter.before_submit(selection_ref="review-grasp")
    assert host.pending and trial.stage == "paused" and not (trial.folder / "grasp-dispatch.json").exists()
