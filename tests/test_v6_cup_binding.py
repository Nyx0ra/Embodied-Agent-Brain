"""Independent synthetic measurements exercise both borrowed cup colours."""
from copy import deepcopy

import pytest

from scene_memory.v6_cup_binding import bind_cups


TABLES = dict(map_version="scene-1", unit="m", cup_ids=dict(blue="b", white="w"),
              **{k: dict(table_id=k, coordinate_frame=k + "-local", bounds_m=[0, 0, 1, 1])
                 for k in ("home", "small", "long")})


def packet(n, role):
    fields = {"home": ["home_cups", "home_ids"], "long": ["long_cups"],
              "small": ["small_cups", "carry_allowed", "cup_empty", "small_ids"]}[role]
    return dict(protocol="619-v6-offline/1", run_id="run", request=dict(
        task_id="task", call_id=f"task.{n:03}", kind="observe", subgoal_id="retrieve",
        scene_version=0, after_call=None, fields=fields, execution_authorized=False))


def measure(p, seq, role, colors, target="blue"):
    req = p["request"]
    ref = f"img-{seq}"
    cups = [dict(id=TABLES["cup_ids"][c], color=c, frame_ref=ref, color_confirmed=True,
                 support_verified=True, occluded=False, identity_method="physical_marker",
                 identity_ref=f"{ref}-{c}", identity_verified=True,
                 xy_m=[.2 + .4 * i, .3], radius_m=.05, xy_error_m=.01)
            for i, c in enumerate(colors)]
    return dict(**{k: req[k] for k in ("task_id", "call_id", "scene_version", "subgoal_id", "after_call")},
                run_id=p["run_id"], frame_seq=seq, frame_id=ref, usable=True, unit="m",
                map_version="scene-1", table_id=role, coordinate_frame=role + "-local",
                table_verified=True, inventory_complete=True, cups=cups,
                contents=dict(frame_ref=ref, id=TABLES["cup_ids"][target], verified=True,
                              interior_visible=True, source_ref=ref + "-inside", empty=True))


def source():
    previous = None
    for i, (role, colors) in enumerate((("home", ["white"]), ("long", [])), 1):
        p = packet(i, role)
        previous = bind_cups(p, measure(p, i, role, colors), tables=TABLES, previous=previous)["binding"]
    p = packet(3, "small")
    return p, measure(p, 3, "small", ["blue"]), previous


@pytest.mark.parametrize("change", [
    dict(run_id="another"), dict(call_id="task.009"), dict(table_id="long"), dict(after_call="x"),
    dict(scene_version=False), dict(unit="mm"), dict(map_version="m"), dict(frame_seq=2),
    dict(frame_id="img-1"), dict(coordinate_frame="home-local")])
def test_reject_mismatched_observation(change):
    p, frame, prior = source()
    out = bind_cups(p, dict(frame, **change), tables=TABLES, previous=prior)
    assert out["status"] == "conflict" and out["facts"] == {} and out["binding"] is None


@pytest.mark.parametrize("change, status", [
    (dict(occluded=True), "unknown"), (dict(color_confirmed=False), "unknown"),
    (dict(identity_method="tracker"), "unknown"), (dict(id="b2"), "conflict"),
    (dict(xy_m=[.055, .2]), "unknown"), (dict(xy_m=[1.3, .2]), "conflict"),
    (dict(xy_error_m=-.1), "conflict"), (dict(xy_m=[float("nan"), .2]), "conflict")])
def test_boundaries_and_same_color_replacement(change, status):
    p, frame, prior = source()
    frame["cups"][0].update(change)
    out = bind_cups(p, frame, tables=TABLES, previous=prior)
    assert out["status"] == status and not out["facts"]


@pytest.mark.parametrize("change, status", [
    (dict(id="w"), "conflict"), (dict(frame_ref="img-2"), "conflict"),
    (dict(interior_visible=False), "unknown"), (dict(empty=1), "unknown"), (dict(empty=False), "ready")])
def test_contents_are_separate_from_permission(change, status):
    p, frame, prior = source()
    frame["contents"].update(change)
    snapshot = deepcopy(frame)
    out = bind_cups(p, frame, tables=TABLES, previous=prior)
    assert out["status"] == status and "carry_allowed" not in out["facts"] and frame == snapshot
    if status == "ready":
        assert out["facts"]["cup_empty"] is False
    else:
        assert "cup_empty" not in out["facts"]


def test_incomplete_search_is_not_a_negative():
    p = packet(1, "home")
    prev = bind_cups(p, measure(p, 1, "home", ["blue"]), tables=TABLES)["binding"]
    p = packet(2, "long")
    obs = measure(p, 2, "long", [])
    obs["inventory_complete"] = False
    assert bind_cups(p, obs, tables=TABLES, previous=prev)["facts"] == {}


def test_small_table_cannot_overwrite_long_table_match_or_skip_search():
    p = packet(1, "home")
    initial = bind_cups(p, measure(p, 1, "home", ["white"]), tables=TABLES)["binding"]
    p = packet(2, "long")
    found = bind_cups(p, measure(p, 2, "long", ["blue"]), tables=TABLES, previous=initial)
    assert found["facts"] == {"long_cups": ["blue"]}
    p = packet(3, "small")
    for prev in (initial, found["binding"]):
        assert bind_cups(p, measure(p, 3, "small", ["blue"]), tables=TABLES,
                         previous=prev)["status"] == "conflict"


@pytest.mark.parametrize("integrated, stage", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("target, protected", [("white", "blue"), ("blue", "white")])
def test_current_v6_exchange_accepts_each_subset(target, protected, integrated, stage):
    pytest.importorskip("sgtp.v6.long_task.host")
    from scene_memory.v6_exchange import V6Exchange
    from scene_memory.v6_joint import EvidenceTaskRun
    from scene_memory.v6_host_provider import accept_cup_view
    from scene_memory.v6_intake import ingest
    from scene_memory.v6_log import GOALS
    from scripts.fixture_619_joint import reply_for

    plan = dict(task_id="task", execution_authorized=False, contract=dict(profile="d3-619-rehearsal-v1"),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS["04"].items()])
    port = V6Exchange(EvidenceTaskRun(plan, "task"))
    prev = None
    demo = ("home", [protected, target], dict(other_unchanged=True, audience_ready=True, bowl_ready=True))
    staging = [(demo[0], demo[1], dict(demo[2], bowl_ready=False)),
               ("stage_bowl", [], {}), ("missing", [], {}), ("bowl", [], {})] if stage else []
    for seq, (role, colors, external) in enumerate([
        ("home", [protected], {}), ("long", [], {}), ("small", [target], dict(carry_allowed=True)),
        ("retrieve_cup", [], {}), ("home", [protected, target], dict(other_unchanged=True, returned_same_cup=True)),
        *staging, demo,
        ("tilt_empty", [], {}), ("home", [protected, target], dict(other_unchanged=True, tilted=True,
                                                                 returned=True, correct_cup=True))], 1):
        p = port.next()
        req = p["request"]
        if req["kind"] == "skill_preview":
            assert req["skill"] == role and req["target"] == ("bowl" if role == "stage_bowl" else target)
            reply = reply_for(req, dict(status="completed", stopped=True, returned=True), seq)
        elif role in ("bowl", "missing"):
            assert req["kind"] == "verify_effect" and req["fields"] == ["bowl_ready"]
            obs = measure(p, seq, "home", [], target)
            obs.update(session="synthetic")
            proof = dict(call_id=req["after_call"], frame_ref=obs["frame_id"], source_ref="bowl-frame",
                         independent_of_executor=True, verified=True, ready=True)
            with pytest.raises(ValueError, match="unlinked"):
                accept_cup_view(port, dict(obs, bowl=dict(proof, call_id="foreign")), tables=TABLES)
            obs["bowl"] = dict(proof, verified=role == "bowl")
            receipt = ingest(port, view=obs, config=TABLES)
            assert receipt["missing"] == ([] if role == "bowl" else ["bowl_ready"])
            assert port.run.state["guard_config"]["cup_binding"] == prev
            saved = port.checkpoint()
            port = V6Exchange.resume(plan, saved, run_id=port.run_id, latest_sha256=saved["sha256"])
            continue
        else:
            obs = measure(p, seq, role, colors, target)
            if req["kind"] == "verify_effect":
                proof = dict(call_id=req["after_call"], id=TABLES["cup_ids"][target],
                             verified=True, source_ref="independent")
                obs["action_identity"] = dict(proof, call_id="wrong")
                assert bind_cups(p, obs, tables=TABLES, previous=prev)["status"] == "conflict"
                obs["action_identity"] = proof
            if integrated:
                obs.update(session="synthetic", independent=external)
                saved = port.checkpoint()
                for invalid in (dict(obs, run_id="another"), dict(obs, independent={"cup_empty": True})):
                    with pytest.raises(ValueError):
                        accept_cup_view(port, invalid, tables=TABLES)
                    assert port.checkpoint() == saved
                assert ingest(port, view=obs, config=TABLES)["missing"] == []
                saved = port.checkpoint()
                port = V6Exchange.resume(plan, saved, run_id=port.run_id, latest_sha256=saved["sha256"])
                prev = port.run.state["guard_config"]["cup_binding"]
                assert prev["frames"][-1] == obs["frame_id"]
                continue
            result = bind_cups(p, obs, tables=TABLES, previous=prev)
            assert result["status"] == "ready", result
            assert not external.keys() & result["facts"].keys()
            prev = result["binding"]
            reply = reply_for(req, {**external, **result["facts"]}, seq)
            reply["frame_id"] = obs["frame_id"]
        port.accept(dict(protocol=p["protocol"], run_id=p["run_id"], reply=reply))
    assert port.next()["request"]["kind"] == "simulation_complete"
