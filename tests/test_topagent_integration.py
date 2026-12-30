"""Original external handlers with controlled input and a hard stop before transport."""
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from scripts.review_619_stories import NoSend, instructions
from scripts.check_619_topagent import client_for
from scene_memory.topagent_integration import connect_story, story_progress
from scene_memory.v6_log import digest
from test_posnav_review import linked, trial
from test_topagent_steps import _image
from test_topagent_story_host import _fixtures, _replace_ids, drive_story


def _arrival(linked, station, previous, data, *, reuse=False):
    """Manufactured two-stop navigation links. No transport or physical location."""
    i = data["scene_version"]
    call = f"nav-{i}"
    cap, nav = _replace_ids([linked["capture"], linked["handoff"]],
                            {"desk": station, "nav-2": call, "paired-reply": f"reply-{i}",
                             "host-dispatch-2": f"dispatch-{i}"})
    nav.update(from_station=previous)
    nav["observation_link"].update({k: data[k] for k in (
        "observation_call_id", "after_call_id", "exposure_ns", "image_sha256", "evidence_ref")})
    offset = data["exposure_ns"] - 18
    nav["arrived_ns"] += offset
    cap["arrived_ns"] += offset
    nav["standstill_ns"] += offset
    for event in (*nav["control_events"].values(), *nav["stop_events"].values()):
        event["at_ns"] += offset
    # Give each approach a separate pose, request and controller log segment.
    cap["goal"]["x"] = float(i)
    cap["args"][0] = str(float(i))
    reply = json.loads(cap["stdout"])
    reply["pose"][0] = nav["final_pose"]["x"] = float(i) + .02
    cap["stdout"] = json.dumps(reply) + "\n"
    link = cap["controller_link"]
    link["run"] = 51 if reuse else 50 + i
    for j, line in enumerate(link["log"]["lines"]):
        event = json.loads(line.removeprefix("G1_NAV "))
        event["run"] = link["run"]
        if "goal" in event:
            event["goal"] = list(cap["goal"].values())
        if "pose" in event:
            event["pose"] = reply["pose"]
        link["log"]["lines"][j] = "G1_NAV " + json.dumps(event)
    return dict(navigation=nav, navigation_capture=cap)


@pytest.mark.parametrize("number,expected", [
    ("01", "place_seat"), ("03", "put_bowl"), ("04", "retrieve_cup"), ("04", "reused_controller_run"),
    ("04", "phased_arrival"), ("04", "reused_navigation_phase"), ("04", "motion_observed_moving")])
def test_original_registry_stops_at_unimplemented_first_action(tmp_path, linked, number, expected, record_property):
    """Use only the observation prefix. No approved actions or prefilled execution history."""
    pytest.importorskip("agent_v1.scene_bridge.planning")
    from agent_v1.orchestrator import Limits
    from agent_v1.whole_body import RELEASE, WHOLE_BODY
    from scene_memory.topagent_evidence import StoryEvidence
    from scene_memory.topagent_skills import compare_catalog
    from scene_memory.topagent_story import _FRAME
    from test_topagent_evidence import _packet

    rows = []
    for row in _fixtures(number):
        if row.get("action"):
            break
        rows.append(row)
    wire, turns = NoSend(), deque()
    stations, decisions = {}, []
    for i, row in enumerate(rows, 1):
        sid = row["station_id"]
        profile = deepcopy(linked["stations"]["desk"])
        profile["station_id"] = sid
        profile["goal"]["x"] = float(i)
        stations[sid] = profile

    def frame(ctx):
        i = len(ctx.observations)
        return _packet(ctx, rows[i], i + 1, rows[i]["data"]["exposure_ns"])

    def review(obs):
        i, data = obs["scene_version"] - 1, obs["data"]
        row = rows[i]
        facts = _replace_ids(row["facts"], {row["observation_id"]: obs["observation_id"],
                                            row["data"]["clock_id"]: data["clock_id"]})
        arrival = _arrival(linked, row["station_id"], rows[i-1]["station_id"], data,
                           reuse=expected == "reused_controller_run") if i else {}
        if i and expected in ("phased_arrival", "reused_navigation_phase", "motion_observed_moving"):
            from test_posnav_phases import add_action_updates
            cap = arrival["navigation_capture"]
            request = "same-transport" if expected == "reused_navigation_phase" else f"transport-{i}"
            add_action_updates(cap, arrival["navigation"], request, f"motion-{i}")
            if i == 2 and expected == "motion_observed_moving":
                cap["action_updates"][1]["reply"]["motion_observation"]["state"] = "observed_moving"
        return dict({k: data[k] for k in _FRAME}, observation_id=obs["observation_id"],
                    independent_of_executor=True, source_kind="visual_review", review_ref="view-" + obs["after_call"],
                    stage=row["stage"], station_id=row["station_id"], facts=facts, **arrival)

    evidence = StoryEvidence("run", "task", folder=tmp_path / "source", frame_source=frame, review_source=review)
    ports = dict(evidence.ports(), catalog=compare_catalog(RELEASE, WHOLE_BODY, WHOLE_BODY["shelve_bowl"][3]), stations=stations)
    host = connect_story(instructions()[number], client=client_for(turns), run_id="run", task_id="task",
                         number=number, evidence=ports, limits=Limits(max_calls=24, max_turns=25),
                         registry_for=wire.registry(tmp_path / "ledger", ports, active_controllers=list),
                         action_names=[*WHOLE_BODY, "dexhand_grasp", "navigate"])
    for row in rows:
        turns.extend([("observe", {}), ("review_story", {})])
        host.run(2)
        assert not turns and not host.pending, (evidence.last_issue, host.audit[-1])
        decisions.append(story_progress(host))
    assert not wire.requests and not host.state["verified_actions"]
    if expected == "phased_arrival":
        assert decisions[-1]["required_skill"] == "retrieve_cup", decisions[-1]
        assert decisions[-1]["reason"] == "required_skill_not_registered"
        return
    if expected in ("reused_navigation_phase", "motion_observed_moving"):
        last = decisions[-1]
        assert last["reason"] == expected and last["decision"] == "pause", last
        issue = last["navigation_issue"]
        assert issue["request_id"] == "nav-3" and issue["motion_ref"] == "motion-2"
        assert issue["transport_request_id"] == ("same-transport" if expected.startswith("reused") else "transport-2")
        return
    if expected == "reused_controller_run":
        assert decisions[-1]["reason"] == expected, decisions[-1]
        assert decisions[-1]["decision"] == "pause"
        assert decisions[-1]["navigation_issue"]["request_id"] == "nav-3"
        assert decisions[-1]["navigation_issue"]["controller_run"] == 51
    else:
        assert decisions[-1]["required_skill"] == expected, decisions[-1]
        assert decisions[-1]["reason"] == "required_skill_not_registered"
        assert decisions[-1]["decision"] == "report"
        record_property("missing_handler_" + number, json.dumps(dict(
            sent=False, decisions=decisions, input="controlled_camera_and_state")))


@pytest.mark.parametrize("fault", [None, "no_current_profile", "changed_pose", "unreached_same_station",
                                  "wrong_physical_shelf"])
def test_shelf_reaches_only_selection_with_current_station_and_both_frames(tmp_path, record_property, fault, trial):
    pytest.importorskip("agent_v1.scene_bridge.planning")
    from agent_v1.orchestrator import Limits
    from agent_v1.whole_body import RELEASE, WHOLE_BODY
    from scene_memory.topagent_evidence import StoryEvidence
    from scene_memory.topagent_skills import SHELF, compare_catalog
    from scene_memory.topagent_story import _FRAME
    from test_field_shared_shelf import field_profile, site_fit
    from test_operation_view import limits
    from test_topagent_evidence import _packet

    if SHELF == "example_shelf":
        pytest.skip("native shelf selection requires BRAIN_619_RELEASE from the paired host")
    wire = NoSend()
    row = _fixtures("05")[0]
    profile = field_profile(station_id=row["station_id"])
    if fault == "wrong_physical_shelf":
        # The same word "second" now refers to a different physical board,
        # although TopAgent would still request the same checkpoint.
        profile["level_basis"] = profile["station"]["level_basis"] = "bottom_up"
    facts = row["facts"]
    shelf = facts["shelf"]
    shelf.update(start_pose_ok=True, entry_clear=True, withdrawal_clear=True,
                 **{k: profile[k] for k in ("bowl_instance_id", "rack_instance_id", "layer_count", "level_basis")})
    bowl = row["data"]["objects"][shelf["bowl_id"]]
    bowl.update(color="pink", on=facts["desk"]["table_object_id"], placement_status="direct",
                bbox_xyxy=[290, 200, 350, 280], instance_id=profile["bowl_instance_id"])
    row["data"]["objects"][shelf["rack_id"]]["instance_id"] = profile["rack_instance_id"]

    def frame(ctx):
        i = len(ctx.observations) + 1
        packet = _packet(ctx, row, i, 100*i)
        if fault == "changed_pose" and i == 2:
            packet["state"]["pose_id"] = "moved"
        packet["relations"]["layers"] = [dict(rack_id=shelf["rack_id"], layer=2, boundaries_visible=True,
                                              fully_visible=True, occupancy="free")]
        return packet

    def review(obs):
        data = obs["data"]
        envelope = limits(data, oid=shelf["bowl_id"], skill="shelve_bowl")
        envelope["measurement"]["measurement_ref"] = "depth-" + obs["after_call"]
        extra = {}
        if fault == "unreached_same_station":
            trial["capture"]["reply"].update(outcome="not_reached")
            extra["navigation_capture"] = trial["capture"]
        return dict({k: data[k] for k in _FRAME}, observation_id=obs["observation_id"],
                    independent_of_executor=True, source_kind="visual_review", review_ref="view-" + obs["after_call"],
                    stage=row["stage"], station_id=row["station_id"], facts=facts, shelf_fit=site_fit(profile, obs),
                    operation_envelope=envelope, **extra)

    evidence = StoryEvidence("run", "task", folder=tmp_path / "stage", frame_source=frame, review_source=review,
                             clock=lambda: ("steady", 210))
    catalog = compare_catalog(RELEASE, WHOLE_BODY, WHOLE_BODY["shelve_bowl"][3])
    if fault != "no_current_profile":
        catalog[SHELF]["field_profile"] = profile
    ports = dict(evidence.ports(), catalog=catalog)
    turns = deque()
    host = connect_story(instructions()["05"], client=client_for(turns), run_id="run", task_id="task",
                         number="05", evidence=ports, limits=Limits(max_calls=24, max_turns=25),
                         registry_for=wire.registry(tmp_path / "ledger", ports, active_controllers=list),
                         action_names=[*WHOLE_BODY, "dexhand_grasp"])

    def one(name, **args):
        turns.append((name, args))
        host.run(1)
        result = next(e["result"] for e in reversed(host.audit) if e["event"] == "tool_result")
        assert result["status"] in ("ok", "blocked", "waiting_approval"), (result, evidence.last_issue)
        return result

    one("observe")
    advice = one("review_story")["data"]
    if fault == "unreached_same_station":
        progress = story_progress(host)
        assert progress["reason"] == "not_reached" and progress["decision"] == "pause"
        assert progress["navigation_issue"]["request_id"] == "nav-2"
        assert not wire.requests and not host.pending
        return
    assert advice["decision"] == "review_action", advice
    one("bind_object", target_label="bowl", attributes={"color": "pink"})
    one("bind_object", target_label="rack", attributes={})
    one("decompose", goals=[dict(id="goal", goal="review the desk"), advice["protection_goal"]])
    one("bind_skills", steps=[dict(id="leave-cup", goal="protection", skill=None, null_kind="no_action", args={}),
                              dict(id="step", goal="goal", skill=advice["next_skill"], args=advice["bindings"])])
    one("review_step", action_step="step")
    out = one(advice["next_skill"], step_id="step", **advice["bindings"])
    if fault:
        assert out["status"] == "blocked" and not wire.requests, out
        if fault == "wrong_physical_shelf":
            assert out["error"] == "shelf_release_target_layer_conflict", out
            assert not host.pending
        return
    assert host.status == "waiting_approval", out
    host.approve(host.pending["approval_id"], True, operator="fixture")
    assert not host.state["verified_actions"]
    assert len(wire.requests) == 1, [row for row in host.audit if row.get("stage")][-4:]
    request, = wire.requests
    assert request["sent"] is False and request["kind"] == "selection"
    assert request["task"] == SHELF == WHOLE_BODY["shelve_bowl"][0]
    assert request["step"] == 40000
    record_property("closed_transport_05", json.dumps(wire.boundary(host)))


def test_combined_drawer_uses_one_native_verification_and_no_second_close(tmp_path):
    from test_topagent_cleanup_story import combined_rows
    host, trace, calls, _ = drive_story(tmp_path, "03", combined_rows(), pinned=True)
    assert [c[1] for c in calls] == ["put_bowl", "discard_right", "move_box"]
    assert host.state["verified_actions"] == [c[0] for c in calls]
    assert trace[-1]["decision"] == "complete"


@pytest.mark.parametrize("other_on_table", [False, True])
def test_native_discard_entry_in_isolation(tmp_path, record_property, other_on_table):
    """Test only the right-bin consumer. No drawer success is inserted into the host."""
    pytest.importorskip("agent_v1.external")
    from agent_v1 import integration, object_binding
    from agent_v1.external import build_registry
    from agent_v1.orchestrator import Limits
    from agent_v1.selection import SelectionLedger
    from scene_memory.topagent_cleanup_story import discard_bindings, review_cleanup
    from scene_memory.topagent_steps import observation_handlers

    prefix = _fixtures("03")[:4]
    source = prefix[-1]["data"]
    intent = review_cleanup(prefix)
    assert intent["next_skill"] == "discard_carton"
    args = discard_bindings("discard_right", intent["bindings"])
    carton = source["objects"][args["object_id"]]
    box = source["objects"][prefix[-1]["facts"]["discard"]["box_object_id"]]
    box.update(on=carton["on"], placement_status="direct")
    if not other_on_table:
        box["discardable"] = False

    def frame(ctx):
        i = len(ctx.observations) + 1
        jpeg = _image(i)
        return dict(run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id, after_call_id=None,
                    serial="device", session="A", frame_id=i, baseline_frame_id=i-1, map_version="local",
                    baseline_timestamp_ms=i*100-5, device_timestamp_ms=i*100, producer_age_s=.02,
                    image_size=[640, 480], sha256=sha256(jpeg).hexdigest(),
                    timestamp_source="exposure", exposure_ns=i*100, clock_id="steady"), jpeg

    def inventory(jpeg, data):
        objects = deepcopy(source["objects"])
        receipt = digest(objects)
        link = {k: data[k] for k in ("run_id", "task_id", "observation_call_id", "image_sha256", "evidence_ref")}
        relation = dict(link, source_kind="visual_review", synthetic=False,
                        receipt_sha256=receipt, disposal=source["disposal"],
                        support=[dict(object_id=oid, table_id=obj["on"], direct=True, contact_visible=True)
                                 for oid, obj in objects.items() if "on" in obj])
        return dict(data, robot_station="pedal", held=None, objects=objects, receipt_sha256=receipt,
                    relation_evidence=relation)

    def no_effect(*_):
        pytest.fail("No real terminal result is available")

    observe, _ = observation_handlers(lambda: host, frame, inventory, no_effect)
    wire = NoSend()
    registry = build_registry(provider=object_binding.load_provider(), observe=observe, verify_effect=no_effect,
                              still_current=lambda ctx, obs: obs == ctx.observations[-1],
                              active_controllers=list, selector=wire, submit=wire.submit,
                              ledger=SelectionLedger(tmp_path / "ledger", transport=wire.transport))
    step = dict(id="drop", goal="goal", skill="discard_right", args=args)
    turns = deque([("observe", {}), ("bind_object", {"target_label": "carton"}),
                   ("bind_object", {"target_label": "trash bin"}),
                   ("decompose", dict(goals=[dict(id="goal", goal="Review the current disposal station")])),
                   ("bind_skills", dict(steps=[step])), ("discard_right", dict(step_id="drop", **args))])
    host = integration.start("Review this disposal step", client=client_for(turns), registry=registry,
                             run_id="run", task_id="task", scene_version=0, limits=Limits(max_calls=24, max_turns=25))
    host.run(len(turns))
    assert host.status == "waiting_approval", [e["result"] for e in host.audit if e["event"] == "tool_result"]
    host.approve(host.pending["approval_id"], True, operator="fixture")
    assert host.state["verified_actions"] == []
    if other_on_table:
        assert not wire.requests
        assert any("cannot distinguish" in (e.get("error") or "") for e in host.audit)
        return
    assert len(wire.requests) == 1, [e for e in host.audit if e.get("stage")][-4:]
    record = wire.boundary(host)
    from agent_v1.whole_body import WHOLE_BODY
    assert record["kind"] == "selection" and record["task"] == WHOLE_BODY["discard_right"][0]
    record_property("closed_transport_03", json.dumps(dict(record, isolated_step=True)))
