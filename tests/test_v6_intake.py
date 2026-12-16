"""Synthetic intake and recoverable save boundaries. No external services."""
from copy import deepcopy
import json

import pytest

pytest.importorskip("sgtp.v6.long_task.host")
from scene_memory.v6_exchange import V6Exchange, PROTOCOL
from scene_memory.v6_intake import collect_once, ingest
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS
from scripts.fixture_619_joint import placement_policy, reply_for


def start(task="05", policy=True):
    plan = dict(task_id="t", execution_authorized=False,
                contract=dict(profile="d3-619-rehearsal-v1", people=3),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS[task].items()])
    config = placement_policy() if task == "05" and policy else None
    return V6Exchange(EvidenceTaskRun(plan, "t", placement_policy=config))


def resume(port, cp):
    return V6Exchange.resume(port.run.plan, json.loads(json.dumps(cp)), run_id=port.run_id,
                             latest_sha256=cp["sha256"])


def view_for(packet, seq, **facts):
    req = packet["request"]
    scope = {k: req[k] for k in ("task_id", "subgoal_id", "call_id", "scene_version", "after_call")}
    return dict(scope, run_id=packet["run_id"], frame_id=f"sim-{seq:03}", frame_seq=seq, usable=True,
                session="synthetic", source_ref=f"camera-{seq}", verified=True,
                method="independent_observation", observed=facts)


def shelf(packet):
    return view_for(packet, 1, bowl_bound=True, shelf_free=True, white_bound=True, original_id="white-1")


def reply(port, req, **data):
    return dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply_for(req, data, 0))


@pytest.mark.parametrize("task", GOALS)
def test_save_before_callback_no_recollect_after_timeout(task):
    port, saved, calls = start(task), [], []

    def collect(packet):
        assert saved[-1] == port.checkpoint()
        assert set(packet) == {"request", "run_id", "protocol", "reply_schema"}
        calls.append(packet["request"]["call_id"])
        packet["request"].clear()
        return None

    blocked = collect_once(port, collect, saved.append)
    assert not blocked["consumed"] and blocked["packet"]["request"]["kind"] == "query_call"
    port = resume(port, saved[0])
    assert collect_once(port, collect, saved.append) == blocked
    assert calls == [blocked["packet"]["request"]["call_id"]]
    assert saved[0] == saved[1]


def test_failed_saves_do_not_publish_unpersisted_state():
    port = start()
    initial = port.checkpoint()
    writes = []

    def save(cp):
        if writes:
            raise OSError("offline store unavailable")
        writes.append(cp)

    with pytest.raises(OSError):
        collect_once(port, shelf, save)
    assert port.checkpoint() == writes[0]
    assert port.next()["request"]["kind"] == "query_call"
    other = start()
    before = other.checkpoint()
    with pytest.raises(OSError):
        collect_once(other, lambda _: pytest.fail("collector ran before save"), save)
    assert other.checkpoint() == before
    assert initial["snapshot"]["state"]["pending"] is None


def test_pending_changed_while_collecting():
    port = start()

    def collect(packet):
        ingest(port, view=shelf(packet))
        return shelf(packet)

    with pytest.raises(ValueError, match="changed"):
        collect_once(port, collect, lambda cp: None)
    assert port.next()["request"]["skill"] == "shelve_bowl"


def test_late_observation_and_control_confirmation_after_restart():
    port = start()
    saved = []
    late = []
    collect_once(port, lambda p: late.append(shelf(p)), saved.append)
    port = resume(port, saved[-1])
    ingest(port, view=late[0], save=saved.append)
    result = collect_once(port, lambda p: pytest.fail("unexpected preview dispatch"), saved.append)
    req = result["packet"]["request"]
    assert req["skill"] == "shelve_bowl" and not result["consumed"]
    unconfirmed = reply(port, req, status="unknown", stopped=True, returned=False)
    assert ingest(port, reply=unconfirmed, save=saved.append)["unresolved"]
    port = resume(port, saved[-1])
    with pytest.raises(ValueError, match="duplicate"):
        ingest(port, reply=unconfirmed, save=saved.append)
    assert port.checkpoint() == saved[-1]
    assert port.next()["request"]["kind"] == "query_call"
    final = reply(port, req, status="completed", stopped=True, returned=True)
    assert not ingest(port, reply=final, save=saved.append)["unresolved"]
    assert port.next()["request"]["after_call"] == req["call_id"]


def test_mixed_inputs_and_failure_do_not_consume():
    port = start()
    obs = shelf(port.next())
    before = port.checkpoint()
    for data in [{}, dict(view=obs, reply={}), dict(view=obs, regions={}), dict(view=obs, config={}),
                 dict(view=obs, initial_reference={}), dict(clarification={}, regions={}),
                 dict(view=dict(obs, observed=dict(obs["observed"], control_accepted=True))),
                 dict(view=dict(obs, observed=dict(obs["observed"], bowl_bound=1)))]:
        with pytest.raises(ValueError):
            ingest(port, **data)
        assert port.checkpoint() == before


def test_no_white_measurement_no_first_preview():
    port = start(policy=False)
    packet = port.next()
    assert "white_bound" in ingest(port, view=shelf(packet))["unknown"]
    assert port.next()["request"]["kind"] == "observe"


def test_box_control_cannot_come_from_rgb():
    port = start()
    ingest(port, view=shelf(port.next()))
    req = port.next()["request"]
    ingest(port, reply=reply(port, req, status="completed", stopped=True, returned=True))
    ingest(port, view=view_for(port.next(), 2, right_shelf=True, stable=True, withdrawn=True))
    view = view_for(port.next(), 3, box_bound=True, box_empty=True, contents_visible=True, mat_free=True)
    view.update(box_id="box", mat_id="mat")
    view["control"] = dict({k: view[k] for k in ("run_id", "task_id", "call_id", "frame_id", "box_id", "mat_id")},
                           verified=True, accepted=True, source_ref="receiver")
    before = port.checkpoint()
    for bad in (dict(view, observed=dict(view["observed"], control_accepted=True)),
                dict(view, control=dict(view["control"], mat_id="other"))):
        with pytest.raises(ValueError):
            ingest(port, view=bad)
        assert port.checkpoint() == before
    ingest(port, view=deepcopy(view))
    assert port.next()["request"]["skill"] == "move_box"
