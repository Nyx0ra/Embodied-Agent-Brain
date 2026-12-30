"""Use TopAgent's native lease and approval schema, with no controller or selector."""
import pytest

from scene_memory.topagent_shelf_station import ENTRY, build_station_registry, review_station_trace
from scene_memory.topagent_shelf_review import shelf_step_verdict
from scene_memory.topagent_skills import SHELF
from scene_memory.v6_log import digest
from test_field_shared_shelf import story_shelf_pair
from test_field_shelf_return import START, folder
from test_topagent_shelf_review import field_call


@pytest.fixture
def operator(story_shelf_pair):
    external = pytest.importorskip("agent_v1.external")
    from agent_v1.tools import CallContext

    session, reviews, catalog, args = story_shelf_pair
    session.state["story_context"]["catalog"] = digest(catalog)
    session.state["calls"]["move"] = dict(skill="shelve_bowl", role="action", native_return=True,
                                         status="running", step_id="step", scene_version=5, args=args,
                                         approved_by="reviewer")
    captures, active = [], []
    lease = external.ControllerLease()

    def capture(row):
        captures.append(row)
        if session.state.get("lost"):
            raise TimeoutError
        return True

    registry = build_station_registry(
        provider=None, observe=lambda *_: None, verify_effect=lambda *_: None,
        still_current=lambda *_: True, active_controllers=lambda: active,
        submit=capture, session_for=lambda: session, catalog=catalog, lease=lease,
        review_for=lambda obs: reviews[obs["observation_id"]])
    spec = registry.get("shelve_bowl")
    assert spec.requires_approval and spec.meta["native_return"]
    ctx = CallContext("run", "task", "move", "step", spec.name, 5, tuple(session.state["observations"]),
                      emit=lambda stage, **data: None)
    return session, registry, lease, active, captures, lambda: spec.handler(args, ctx)


def test_integrated_entry_binds_launch_and_reuses_original_return(operator, folder):
    session, registry, lease, _, captures, act = operator
    result = act()
    assert result["status"] == "pending", result
    request, = captures
    assert request["cwd"] == "g1config"
    assert request["argv"] == ["bash", "run.sh", "vla", SHELF, "40000"]
    assert request["entrypoint"] == ENTRY
    assert not set(request).intersection(("selected_argv", "stop_argv", "selection"))
    assert lease.owner == ("run", "task", "move")
    trace = review_station_trace(request, logs_dir=folder.parent, directory=folder.name,
                                 started_ns=START, ended_ns=START+6*10**9)
    assert trace["call_id"] == request["call_id"] and not trace["control_returned"]
    with pytest.raises(ValueError, match="shelf_station_trace_conflict"):
        review_station_trace(request, logs_dir=folder.parent, directory="other",
                             started_ns=START, ended_ns=START+6*10**9)
    call = dict(session.state["calls"]["move"], call_id="move", handoff=result["data"]["handoff"])
    result = dict(status="ok", data=dict(call["handoff"], control_returned=True))
    with pytest.raises(ValueError):
        registry.accept_return(call, dict(result, data=dict(result["data"], step=50000)), "run", "task")
    assert lease.owner == ("run", "task", "move")
    assert registry.accept_return(call, result, "run", "task")["data"]["entrypoint"] == ENTRY
    assert lease.owner is None


def test_rejected_before_handoff_and_unknown_after(operator):
    session, _, lease, active, captures, act = operator
    active.append("navigation")
    assert act()["data"]["error"] == "unknown_or_busy_controller"
    assert lease.owner is None and not captures
    active.clear()
    call = session.state["calls"]["move"]
    call["approved_by"] = None
    assert act()["data"]["error"] == "approved_native_shelf_call_required"
    assert lease.owner is None and not captures
    call["approved_by"] = "reviewer"
    session.state["lost"] = True
    assert act()["status"] == "unknown"
    assert act()["status"] == "rejected"
    assert lease.owner == ("run", "task", "move") and len(captures) == 1


def test_native_export_cannot_substitute_for_same_call_loading_or_control(field_call, folder):
    ctx = field_call["ctx"]
    action, before = ctx.target, ctx.observations[0]
    loaded = field_call["process"]["loaded_adapter"]
    info = dict(artifact_id=loaded["artifact_id"], task=SHELF, step=40000, entrypoint=ENTRY)
    action.update(handoff=info.copy(), native_return=True)
    field_call["receipt"]["result"]["data"].update(info)
    request = dict(info, skill=action["skill"], run_id=ctx.run_id, task_id=ctx.task_id,
                   call_id=action["call_id"], step_id=ctx.step_id, scene_version=action["scene_version"],
                   cwd="g1config", argv=["bash", "run.sh", "vla", SHELF, "40000"],
                   observation_id=before["observation_id"], image_sha256=before["data"]["image_sha256"],
                   expected_weight_sha256=loaded["weight_sha256"], args=action["args"])
    assert shelf_step_verdict(**field_call)["reason"] == "same_call_shelf_station_trace_required"
    trace = review_station_trace(request, logs_dir=folder.parent, directory=folder.name,
                                 started_ns=START, ended_ns=START+6*10**9)
    loaded["station_trace"] = dict(trace, call_id="previous")
    assert shelf_step_verdict(**field_call)["reason"] == "same_call_shelf_station_trace_required"
    loaded["station_trace"] = trace
    assert shelf_step_verdict(**field_call)["conclusion"] == "success"
    loaded.pop("weight_sha256")
    assert shelf_step_verdict(**field_call)["reason"] == "same_call_shelf_adapter_required"
