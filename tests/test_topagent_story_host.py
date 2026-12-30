"""Native integration tests. Generated providers and scripted planner. No device, motion or network."""
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json

import pytest

pytestmark = pytest.mark.usefixtures("example_shelf_catalog")

from scene_memory.topagent_skills import SHELF
from scene_memory.topagent_story import _FRAME, review_story
from scene_memory.topagent_story_host import story_registry
from scene_memory.v6_log import digest
from scripts.check_619_topagent import client_for
from test_topagent_shelf_review import shelf_bundle
from test_topagent_steps import _events, _image


def _replace_ids(value, ids):
    if isinstance(value, dict):
        return {key: _replace_ids(item, ids) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_ids(item, ids) for item in value]
    return ids.get(value, value) if isinstance(value, str) else value


def _fixtures(number, **kwargs):
    if number == "01":
        from test_topagent_guest_story import guest_rows
        return guest_rows(**kwargs)
    if number == "02":
        from test_topagent_table_story import table_rows
        return table_rows(**kwargs)
    if number == "03":
        from test_topagent_cleanup_story import cleanup_rows
        return cleanup_rows(**{"discard": "discard_right", **kwargs})
    if number == "04":
        from test_topagent_borrow_story import borrow_rows
        return borrow_rows(**kwargs)
    from test_topagent_desk_story import desk_rows
    return desk_rows(**kwargs)


def _specs(rows, handoff):
    from dataclasses import replace
    from agent_v1.tools import SkillSpec, ToolRegistry
    from agent_v1.workstation import register_workstation_skills

    def forbidden(_):
        raise AssertionError("No workstation submission in a contract test")

    registered = register_workstation_skills(ToolRegistry(), submit=forbidden)
    seen = set()
    for row in rows:
        action = row.get("action")
        if not action or action["skill"] in seen:
            continue
        name = action["skill"]
        seen.add(name)
        if registered.get(name):
            # Exercise the real schema and return_fields, with no command builder or transport.
            yield replace(registered.get(name), handler=handoff)
            continue
        props = {key: (dict(type="string", maxLength=64) if isinstance(value, str)
                       else dict(type="integer", minimum=0, maximum=3))
                 for key, value in action["args"].items()}
        fields = dict(control_returned=True)
        yield SkillSpec(name, "In-memory test boundary", dict(type="object", properties=props,
                        required=list(props), additionalProperties=False), handoff, requires_approval=True,
                        meta=dict(provider="external", return_fields=fields))


def _slots(row):
    slots = [row["facts"]["slots"][key] for key in ("left", "center", "right")]
    return [row["data"]["objects"][item["object_id"]]["color"] if item else None for item in slots]


def _fixed_cup_reference(number, rows):
    """Use one host ID for the protected physical cup across its fixture observations."""
    if number not in ("04", "05"):
        return rows, None
    opening = rows[0]["data"]["objects"]
    color = "white" if number == "05" else next(o["color"] for o in opening.values() if o["noun"] == "cup")
    protected = next(oid for oid, o in opening.items() if o["noun"] == "cup" and o["color"] == color)
    aliases = {oid: protected for row in rows for oid, o in row["data"]["objects"].items()
               if o["noun"] == "cup" and o.get("color") == color}
    scoped = _replace_ids(rows, aliases)
    for row in scoped:
        data = row["data"]
        data["objects"] = {aliases.get(key, key): obj for key, obj in data["objects"].items()}
        if row.get("action"):
            row["action"]["args"].pop("protected_id", None)
    return scoped, protected


def drive_story(tmp_path, number, rows, *, change=None, alter=None, options=None, pinned=False, answer=None,
                stop_before=None, protection_override=None, change_preaction=None, link_effect_to_preaction=True,
                native_slot=False, exposure_error_ns=0):
    """A test-only client follows the real story query. Only generated rows enter this driver."""
    pytest.importorskip("agent_v1.integration")
    from agent_v1.orchestrator import Limits
    from scene_memory.topagent_session import start_reviewed

    rows, protected = _fixed_cup_reference(number, rows)
    if protection_override:
        protected = protection_override
    scoped, replies = {}, {}
    stations = {r["station_id"]: dict(station_id=r["station_id"], frame_id="fixture-map",
                    map_version=r["data"]["map_version"], unit="m", angle_unit="rad",
                    goal=dict(x=float(i), y=0., yaw=.1), position_tolerance_m=.1, yaw_tolerance_rad=.12)
                for i, r in enumerate(rows)}
    turns, plan, submitted, trace = deque(), [], [], []
    receipts, reviews, bundles, captures = {}, {}, {}, {}
    ids = {}
    index = frame_number = 0

    def one(name, **args):
        assert not turns and host.status == "ready", (name, host.status, host.audit[-2:])
        turns.append((name, args))
        host.run(1)
        result = next((e["result"] for e in reversed(host.audit) if e["event"] == "tool_result"), {})
        if protection_override and name == "decompose" and result.get("status") == "refused":
            assert result["object_id"] == protection_override and result["goal_id"] == "protection"
            return result
        assert result.get("status") in ("ok", "waiting_approval", "waiting_user", "completed", "paused", "blocked"), (
            index, name, result, host.audit[-3:])
        return result

    def handoff(args, ctx):
        submitted.append((ctx.call_id, ctx.skill, args))
        return dict(status="pending", data={})

    def native_slot_handoff(args, ctx):
        obs = ctx.observations[-1]
        scope = dict(run_id=ctx.run_id, task_id=ctx.task_id, call_id=ctx.call_id, scene_version=ctx.scene_version)
        geometry = placement_for(dict(scope, skill=ctx.skill, step_id=ctx.step_id, args=args,
                                      observation_id=obs["observation_id"]))
        item = obs["data"]["objects"][args["object_id"]]
        color = item["color"]
        preview = dict(scope, **args, distance_cm=geometry["distance_cm"], color=color, noun=item["noun"],
                       target_text=f"{color} cup", preview_only=False)
        lease.claim((ctx.run_id, ctx.task_id, ctx.call_id))
        submitted.append((ctx.call_id, ctx.skill, args))
        return dict(status="pending", data=dict(handoff=dict(preview=preview), control_returned=False))

    def frame(ctx):
        nonlocal frame_number
        frame_number += 1
        obs_id = next_observation_id()
        preaction = host.state["calls"][ctx.call_id].get("host") == "preaction"
        row = rows[index - 2] if preaction else rows[index - 1]
        captured = _replace_ids(row, ids | {row["observation_id"]: obs_id})
        info = captured["data"]
        bundle = bundles.get(ctx.target["call_id"], {}) if ctx.target else {}
        jpeg = bundle.get("jpeg", _image(frame_number))
        facts = captured["facts"]
        histories = (facts.get("desk", {}).get("white_history"), facts.get("protection_history"))
        error = exposure_error_ns if any(histories) else 0
        stamp = info["exposure_ns"] + (2 * error + 1 if preaction else 0)
        if preaction:
            captured.pop("navigation", None)
        if preaction or error:
            for history in histories:
                if history:
                    history["interval_ns"][0] -= error
                    history["interval_ns"][1] = stamp + 3 * error
        if ctx.target and native_cycle and link_effect_to_preaction:
            before_obs = host.state["observations"][-1]["observation_id"]
            for role in ("box", "discard", "drawer"):
                for event in captured["facts"].get(role, {}).get("events", []):
                    assert event["before"] == ids[rows[index - 2]["observation_id"]]
                    event["before"] = before_obs
        captures[ctx.call_id] = captured, index - int(preaction), frame_number, preaction
        meta = dict(serial="device", session="cam-A", frame_id=frame_number*10, baseline_frame_id=frame_number*10-1,
                    baseline_timestamp_ms=frame_number*100-5, device_timestamp_ms=frame_number*100, producer_age_s=.02,
                    image_size=[640, 480], sha256=sha256(jpeg).hexdigest(), map_version=info["map_version"],
                    run_id=ctx.run_id, task_id=ctx.task_id, observation_call_id=ctx.call_id,
                    clock_id=info["clock_id"], exposure_ns=stamp, timestamp_source="exposure")
        if error:
            meta["exposure_error_ns"] = error
        if ctx.target:
            meta["after_call_id"] = ctx.target["call_id"]
        return meta, jpeg

    def inventory(jpeg, data):
        row = captures[data["observation_call_id"]][0]
        items = deepcopy(row["data"]["objects"])
        info = dict(data, objects=items, robot_station=row["station_id"], held=None,
                    receipt_sha256=digest(items))
        relation = {key: info[key] for key in ("run_id", "task_id", "observation_call_id",
                                               "image_sha256", "evidence_ref", "receipt_sha256")}
        relation.update(source_kind="visual_review", synthetic=False, support=[], boxes=[], layers=[])
        # Generate provider-format receipts only from the explicit fixture relationships.
        for oid, obj in items.items():
            if obj.get("on") and obj.get("placement_status") == "direct":
                relation["support"].append(dict(object_id=oid, table_id=obj["on"], direct=True, contact_visible=True))
            boxes = row["data"].get("relation_review", {}).get("boxes", {})
            if oid in boxes:
                relation["boxes"].append(dict(box_id=oid, bottom_visible=True, fully_visible=True,
                                               occupancy=boxes[oid]))
        if "disposal" in row["data"]:
            relation["disposal"] = row["data"]["disposal"]
        if row["stage"] == "desk_opening":
            bowl, rack = (row["facts"]["shelf"][k] for k in ("bowl_id", "rack_id"))
            items[bowl]["color"] = "pink"
            relation["support"].append(dict(object_id=bowl, table_id=row["facts"]["desk"]["table_object_id"],
                                             direct=True, contact_visible=True))
            relation["layers"].append(dict(rack_id=rack, layer=2, boundaries_visible=True,
                                           fully_visible=True, occupancy="free"))
            relation["receipt_sha256"] = info["receipt_sha256"] = digest(items)
        return dict(info, relation_evidence=relation)

    def review_for(obs):
        if obs["observation_id"] not in reviews:
            station_review(obs)
        return deepcopy(reviews[obs["observation_id"]])

    def original(run, task, call):
        return deepcopy(receipts[call])

    def station_review(obs):
        row, source_index, frame_id, preaction = captures[obs["after_call"]]
        review = {k: obs["data"][k] for k in _FRAME}
        review.update(observation_id=obs["observation_id"], independent_of_executor=True,
                      source_kind="visual_review", review_ref=f"fixture-review-{frame_id}",
                      stage=row["stage"], station_id=row["station_id"], facts=deepcopy(row["facts"]),
                      navigation=deepcopy(row.get("navigation")))
        nav = review.get("navigation")
        if nav:
            profile = stations[nav["station_id"]]
            nav.update(measured=True, final_pose=dict(profile["goal"]), alignment_error_m_rad=[.01, .01],
                       frame_id=profile["frame_id"], unit="m", angle_unit="rad",
                       stop_events=_events(nav["navigation_call_id"], nav, navigation=True))
        if change and not preaction:
            change(source_index, review)
        if change_preaction and preaction:
            change_preaction(source_index, review)
        reviews[obs["observation_id"]] = review

    def cup_view(obs, row):
        data = obs["data"]
        slots = row["facts"]["slots"]
        return dict(run_id="run", task_id="task", observation_id=obs["observation_id"],
                    image_sha256=data["image_sha256"], evidence_ref=data["evidence_ref"], verified=True,
                    independent_of_executor=True, source_kind="visual_review", review_ref=f"cup-track-{index}",
                    table_id=row["facts"]["table_id"], table_instance_id=row["facts"]["table_instance_id"],
                    station="brown", cup_area_visibility="full",
                    demo_slots=_slots(row), slot_objects=[slots[k] for k in ("left", "center", "right")],
                    clock_id=data["clock_id"], exposure_ns=data["exposure_ns"])

    def cup_before(sid, obs):
        row = captures[obs["after_call"]][0]
        args = next(step["args"] for step in plan if step["id"] == sid)
        view = cup_view(obs, row)
        if native_slot:
            src, = [i for i, item in enumerate(view["slot_objects"]) if item and item["object_id"] == args["object_id"]]
            dst, = [i for i, item in enumerate(view["slot_objects"]) if item is None]
            params = dict(src=src, dst=dst)
        else:
            params = {k: args[k] for k in ("src", "dst")}
        facts = row["facts"]
        item = view["slot_objects"][params["src"]]
        color = row["data"]["objects"][item["object_id"]]["color"]
        goal = dict(skill="move_slot", target="brown." + color, parameters=params, execution_authorized=False)
        return goal, dict(view, **params, step_id=sid, object_id=item["object_id"], instance_id=item["instance_id"],
                          reference_slots=_slots(rows[0]), same_surface=facts["same_surface"],
                          axis_verified=facts["axis_verified"], destination_free=view["demo_slots"][params["dst"]] is None,
                          path_clear=facts["path_clear"], offset_m=facts["offset_m"],
                          **{k: facts[k] for k in ("axis_in_plan", "axis_frame_id", "slot_axis_m", "measurement_ref")},
                          bypass_clear=facts["bypass_clear"], other_table_unchanged=facts["other_table_unchanged"],
                          empty=True, stable=item["stable"], hands_free=facts["hands_clear"], interior_visible=True,
                          identity_method="independent_review", identity_ref="two-table-tracker")

    def effects(ctx):
        bundle = bundles[ctx.target["call_id"]]
        if ctx.target["skill"] == "shelve_bowl":
            return bundle
        obs = ctx.observations[-1]
        current = captures[obs["after_call"]][0]
        proposal = next(e["proposal"] for e in reversed(host.audit) if e.get("stage") == "review_used")
        review = dict(cup_view(obs, current), after_call_id=ctx.target["call_id"], proposal_sha256=digest(proposal),
                      attempt=1, plan_sha256=sha256(bundle["raw_plan"]).hexdigest(), interrupted=False,
                      instance_id=proposal["instance_id"], protected_unchanged=current["facts"]["protected_stationary"],
                      destination_matched=True, moved_object_ids=current["facts"]["moved_object_ids"],
                      released=current["facts"]["released"], hand_clear=current["facts"]["hands_clear"],
                      stable=True, upright=True)
        return dict(bundle, review=review)

    def deliver(spec, cid, row):
        control = dict(row["action"]["control"], **spec.meta["return_fields"])
        if spec.name == "shelve_bowl":
            args = row["action"]["args"]
            result = shelf_bundle(tmp_path / cid, call_id=cid, bowl_id=args["bowl_id"], rack_id=args["rack_id"],
                                  offset_ns=row["data"]["exposure_ns"]-3_250_000_000, clock=control["clock_id"])
            control.update(result.control)
            bundles[cid] = dict(effect=result.effect, review_bytes=result.review_bytes, jpeg=result.jpeg)
        elif spec.name in ("move_slot", "dexhand_grasp"):
            proposal = next(e["proposal"] for e in reversed(host.audit) if e.get("stage") == "review_used")
            offset = row["facts"]["final_plan_offset_m"]
            status = "side_release_commanded"
            raw = json.dumps(dict(status=status, attempts=[dict(status=status, check=dict(accepted=True))])).encode()
            file = json.dumps(dict(finish="left" if offset > 0 else "right", shift=[0, offset, 0],
                                   object=dict(B=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]))).encode()
            bundles[cid] = dict(raw=raw, raw_plan=file)
            control.update(proposal_sha256=digest(proposal), result_sha256=sha256(raw).hexdigest(),
                           plan_sha256=sha256(file).hexdigest())
            if spec.name == "dexhand_grasp":
                preview = host.state["calls"][cid]["handoff"]["preview"]
                control.update(request=dict(prompt=preview["target_text"], place=preview["place"],
                                            distance_cm=preview["distance_cm"], execute=True, attempts=1),
                               result=json.loads(raw))
                assert lease.owner == ("run", "task", cid)
        control["control_events"] = _events(cid, control)
        envelope = dict(run_id="run", task_id="task", call_id=cid, scene_version=host.pending["scene_version"],
                        result=dict(status="ok", data=control))
        receipts[cid] = deepcopy(envelope)
        result = host.deliver(envelope)
        if spec.name == "dexhand_grasp":
            assert lease.owner is None
            assert result["data"]["outcome"] == "side_release_commanded"
            assert result["data"]["physical_success_proven"] is False

    def propose(advice):
        args = advice["bindings"]
        name = advice["next_skill"]
        obs = host.state["observations"][-1]
        for key, oid in args.items():
            if key.endswith("_id"):
                item = obs["data"]["objects"][oid]
                attrs = {"color": item["color"]} if item.get("color") else {}
                one("bind_object", target_label=item["noun"], attributes=attrs)
        if not plan:
            goals = [dict(id="goal", goal="review the current room")]
            if native_cycle and protected:
                constraint = deepcopy(advice["protection_goal"])
                if protection_override:
                    constraint["protected_ids"] = [protection_override]
                else:
                    assert constraint["protected_ids"] == [protected]
                goals.append(constraint)
                plan.append(dict(id="leave-cup", goal="protection", skill=None, null_kind="no_action", args={}))
            if one("decompose", goals=goals)["status"] == "refused":
                return None
        sid = "step" + str(len(plan)+1)
        plan.append(dict(id=sid, goal="goal", skill=name, args=deepcopy(args)))
        one("bind_skills", steps=deepcopy(plan))
        if name in ("shelve_bowl", "move_slot", "dexhand_grasp"):
            pre = one("review_step", action_step=sid)["data"]
            assert pre["decision"] in ("review_with_operator", "review_plan"), pre
        result = one(name, step_id=sid, **args)
        if result.get("status") == "blocked":
            return sid
        assert host.status == "waiting_approval", (index, result, host.pending)
        if alter:
            alter(index, reviews, receipts)
        host.approve(host.pending["approval_id"], True, operator="fixture")
        return sid

    catalog = {SHELF: dict(configured=True, instruction_matches=True, release_step=40000,
                           simulation_tools=["shelve_bowl"])}
    build_registry = story_registry
    if pinned:
        from functools import partial
        from agent_v1.object_binding import load_provider
        bridge = pytest.importorskip("agent_v1.scene_bridge.continuation")
        build_registry = partial(bridge.story_registry, load_provider())
    skills = list(_specs(rows, handoff)) or list(_specs(_fixtures(number), handoff))
    native = {}
    if native_slot:
        from dataclasses import replace
        from agent_v1.external import ControllerLease, build_registry as native_registry
        from scene_memory.topagent_native_slot import native_slot_placement

        def forbidden(_):
            pytest.fail("Offline acceptance cannot submit a workstation command")

        lease = ControllerLease()
        placement_for = native_slot_placement(lambda: host)
        upstream = native_registry(provider=None, observe=lambda *_: None, verify_effect=lambda *_: None,
                                   still_current=lambda *_: True, active_controllers=lambda: [],
                                   submit=forbidden, placement_for=placement_for, lease=lease)
        skills = [spec for spec in skills if spec.name != "move_slot"]
        upstream.register(replace(upstream.get("dexhand_grasp"), handler=native_slot_handoff), replace=True)
        skills.append(upstream.get("dexhand_grasp"))
        native["native_registry"] = upstream
    ports = dict(frame_for=frame, inventory_for_frame=inventory, receipt_for=original,
                 review_for=review_for, still_current=lambda *_: True, effect_for=effects,
                 catalog=catalog, cup_before=cup_before, options_for=options or (lambda: replies),
                 stations=stations)
    client = client_for(turns)
    registry = build_registry(number, actions=skills, session_for=lambda: host, **ports, **native)
    client.max_calls = 128  # Recorded in-process transport only, including every read-only query.
    from scripts.review_619_stories import instructions
    host = start_reviewed(instructions()[number], registry=registry, client=client, scene_version=0,
                          run_id="run", task_id="task", limits=Limits(max_turns=128, max_replans=10, max_calls=128))
    native_cycle = hasattr(host, "_preflight")

    def next_observation_id():
        return f"task:o{host.state['observations_made'] + 1:04d}"

    sid = advice = None
    for index, row in enumerate(rows, 1):
        if index == stop_before:
            break
        if row.get("action"):
            assert advice["decision"] == "review_action", (index, advice)
            sid = propose(advice)
            if host.status != "waiting_external":
                assert alter or change or change_preaction or protection_override, (index, host.audit[-1])
                break
            cid, name, submitted_args = submitted[-1]
            expected = row["action"]["args"]
            if native_slot and row["action"]["skill"] == "move_slot":
                assert name == "dexhand_grasp"
                assert submitted_args == dict(object_id=expected["cup_id"],
                                              place="left" if expected["src"] > expected["dst"] else "right")
            else:
                assert (name, submitted_args) == (row["action"]["skill"], expected)
            ids[row["action"]["call_id"]] = cid
            ids[row["observation_id"]] = next_observation_id()
            deliver(registry.get(name), cid, row)
        else:
            ids[row["observation_id"]] = next_observation_id()
        if not native_cycle or row.get("action") is None:
            one("observe")
        obs = host.state["observations"][-1]
        assert obs["observation_id"] == ids[row["observation_id"]]
        review_for(obs)
        if row.get("action"):
            result = (next(e for e in reversed(host.audit) if e["event"] == "verification" and e["target"] == cid)
                      if native_cycle else one("verify_effect", step_id=sid))
            if result.get("verdict") != "success":
                assert change or not link_effect_to_preaction, (
                    index, result, review_story(host, number, review_for=review_for, receipt_for=original,
                                                stations=stations))
        if native_cycle and host.view()["awaiting_verification"]:
            advice = review_story(host, number, review_for=review_for, receipt_for=original, stations=stations)
        else:
            advice = one("review_story")["data"]
            for query in advice.get("protection_lookups", ()):
                lookup = one("inspect_binding", **query)
                assert lookup["data"]["selected_object_id"] is None
        trace.append(dict(stage=row["stage"], observation=obs["observation_id"], station=row["station_id"],
                          action=obs["target_call_id"], decision=advice["decision"], reason=advice["reason"],
                          verified_calls=list(host.state["verified_actions"]), next_skill=advice.get("next_skill"),
                          bindings=advice.get("bindings"), assisted=advice.get("assisted"),
                          observation_call_id=obs["after_call"], image_sha256=obs["data"]["image_sha256"],
                          status_at_review=host.status))
        if advice["decision"] == "complete":
            one("finish", outcome="success", summary="Test evidence only")
            assert host.status == "completed"
        elif advice["decision"] == "clarify":
            one("clarification", question=advice.get("question_text", advice["reason"]))
            if not answer:
                break
            assert host.status == "waiting_user"
            replies["clarification"] = dict(advice["question"], clarification_id=host.pending["clarification_id"],
                                             region_id=answer)
            host.reply(answer)
            advice = one("review_story")["data"]
            assert advice["decision"] == "observe", advice
        elif advice["decision"] in ("pause", "report", "wait"):
            one("report_missing", missing=advice["reason"], needed_from="environment")
            if advice["decision"] != "wait" or index == len(rows):
                break
            host.resume("A new independent observation is available.")
        elif change and host.view()["awaiting_verification"]:
            break
    scoped.update(review_for=review_for, receipt_for=original, stations=stations)
    return host, trace, submitted, scoped


def _trace(host, trace):
    return json.dumps(dict(
        input="controlled_external_fixtures", real_robot_actions=False, native_host=True,
        scripted_client=True, physical_result="unverified", host_status=host.status,
        instruction=host.state["instruction"],
        decisions=[e["tool"] for e in host.audit if e["event"] == "tool_request"],
        automatic=[e["purpose"] for e in host.audit if e["event"] == "host_call"],
        offline_only_counts={key: host.state[key] for key in ("turns", "calls_made", "model_calls", "replans")},
        trace=trace), ensure_ascii=False)


@pytest.mark.parametrize("number", ["02", "05", "04", "01", "03"])
def test_full_story_reaches_only_its_end(tmp_path, number, record_property):
    rows = _fixtures(number)
    host, trace, submitted, _ = drive_story(tmp_path, number, rows, pinned=True)
    assert host.status == "completed" and trace[-1]["decision"] == "complete", trace[-2:]
    assert host.state["verified_actions"] == [cid for cid, _, _ in submitted]
    assert len(submitted) == len([row for row in rows if row.get("action")])
    assert not host.view()["awaiting_verification"]
    if hasattr(host, "_preflight"):
        automatic = [e for e in host.audit if e["event"] == "host_call"]
        for purpose in ("preaction", "final_story_review", "postaction", "postaction_verify"):
            assert len([e for e in automatic if e["purpose"] == purpose]) == len(submitted)
        if number in ("04", "05"):
            assert host.state["protections"]["protection"]
            assert next(s for s in host.state["steps"] if s["id"] == "leave-cup")["state"] == "no_action"
            assert all("protected_id" not in args for _, _, args in submitted)
    record_property("controlled_story_" + number, _trace(host, trace))


@pytest.mark.parametrize("number,kwargs,count", [
    ("01", dict(clarify=True), 5), ("02", dict(color="white"), 5), ("02", dict(same_order=True), 2),
    ("03", dict(drawer_closed=True), 5), ("03", dict(discard="discard_carton"), 4),
    ("04", dict(color="white"), 3),
])
def test_distinct_story_routes_reach_native_finish(tmp_path, number, kwargs, count):
    host, trace, calls, _ = drive_story(tmp_path, number, _fixtures(number, **kwargs), answer="seat-side")
    assert len(host.state["verified_actions"]) == len(calls) == count
    assert host.status == "completed"
    if number == "01":
        from types import SimpleNamespace
        from scene_memory.topagent_story import _issuer_answer

        prompt = next(e for e in host.audit if e["event"] == "skill_io" and e.get("question_text"))
        reply = next(e for e in host.audit if e["event"] == "user_reply")
        answer = dict(prompt["question"], clarification_id=reply["clarification_id"], region_id=reply["answer"])
        assert _issuer_answer(host, answer)
        other = SimpleNamespace(run_id=host.run_id, task_id=host.task_id, audit=deepcopy(host.audit))
        question = next(e for e in other.audit if e["event"] == "clarification_requested")
        question["question"] = "Unrelated question with the same link"
        assert not _issuer_answer(other, answer)
        assert not _issuer_answer(host, dict(answer, task_id="other"))
        assert [name for _, name, _ in calls] == ["place_seat"] + ["place_water"]*3 + ["place_seat"]
    if number == "02":
        assert any(row["decision"] == "wait" for row in trace)
        assert any(e["event"] == "resumed" for e in host.audit)


@pytest.mark.parametrize("number,count,reason", [
    ("01", 1, "insufficient_confirmed_drinks"),
    ("02", 3, "table_or_cup_identity_changed"),
    ("03", 2, "pedal_order_unknown"),
    ("04", 2, None),
    ("05", 2, "cable_in_zone"),
])
def test_real_host_does_not_advance_past_first_gap(tmp_path, number, count, reason, record_property):
    rows = _fixtures(number)
    size = {"01": 3, "02": 10, "03": 5, "04": 8, "05": 5}[number]

    def missing(i, view):
        if i != size:
            return
        facts = view["facts"]
        if number == "01":
            facts["drinks"][0].pop("contents_ref")
        elif number == "02":
            facts["slots"]["left"]["instance_id"] = "replacement-after-wait"
        elif number == "03":
            drop = facts["discard"]
            drop["events"] = [e for e in drop["events"] if e["kind"] != "lid_closed"]
        elif number == "04":
            facts.pop("process")
        else:
            facts["desk"]["cable_in_zone"] = True

    host, trace, calls, _ = drive_story(tmp_path, number, rows[:size], change=missing, pinned=True)
    assert trace[-1]["decision"] not in ("complete", "review_action"), trace[-1]
    assert reason is None or trace[-1]["reason"] == reason, trace[-1]
    assert len(host.state["verified_actions"]) == count
    if number in ("03", "04"):
        assert host.view()["awaiting_verification"] and len(calls) == count+1
    elif number == "05":
        assert host.status == "paused_missing_evidence" and len(calls) == count
    elif number == "02":
        assert host.status == "waiting_user" and len(calls) == count
    record_property("controlled_gap_" + number, _trace(host, trace))


@pytest.mark.parametrize("fault", ["arrival", "after_stop", "map", "wrong_call", "out_of_bounds", "uncertainty"])
def test_station_change_requires_measured_scoped_arrival_and_physical_stop(tmp_path, fault):
    def change(i, view):
        if i != 2:
            return
        nav = view["navigation"]
        if fault == "arrival":
            nav["measured"] = False
        elif fault == "after_stop":
            nav["standstill_ns"] = view["exposure_ns"]
        elif fault == "map":
            nav["map_version"] = "prior"
        elif fault == "wrong_call":
            nav["stop_events"]["BalanceStand"]["navigation_call_id"] = "other"
        elif fault == "out_of_bounds":
            nav["final_pose"]["x"] += .2
        else:
            nav["alignment_error_m_rad"] = [.2, 0.]

    host, trace, calls, _ = drive_story(tmp_path, "02", _fixtures("02")[:2], change=change)
    assert not calls and trace[-1]["decision"] == "observe" and not host.state["verified_actions"]


def test_changed_review_between_query_and_approval_is_not_dispatched(tmp_path):
    def alter(i, reviews, _):
        reviews["task:o0001"]["review_ref"] = "a-different-review"

    host, _, calls, _ = drive_story(tmp_path, "01", _fixtures("01"), alter=alter)
    assert not calls and host.state["steps"][0]["not_sent"]


def test_long_table_find_reports_only(tmp_path):
    host, trace, calls, _ = drive_story(tmp_path, "04", _fixtures("04", found_long=True))
    assert not calls and trace[-1]["decision"] == "report"
    assert host.status == "paused_missing_evidence" and not host.state["verified_actions"]


@pytest.mark.parametrize("when", [2, 3])
def test_step_and_story_must_agree_about_protected_cup(tmp_path, when):
    def change(i, view):
        if i == when:
            view["facts"]["slots"]["right"]["instance_id"] = "different-white"

    host, trace, calls, _ = drive_story(tmp_path, "02", _fixtures("02")[:3], change=change)
    assert not host.state["verified_actions"]
    if when == 2:
        assert not calls
        if hasattr(host, "_preflight"):
            block = next(e for e in reversed(host.audit) if e["event"] == "action_blocked")
            assert block["step_id"] == host.state["steps"][0]["id"]
        else:
            assert host.state["steps"][0]["not_sent"]
    else:
        assert len(calls) == 1 and host.view()["awaiting_verification"]
        verdict = next(e for e in reversed(host.audit) if e["event"] == "verification")
        assert verdict["reason"] == "step_and_table_inventory_disagree"


@pytest.fixture
def native_story_host():
    pytest.importorskip("agent_v1.integration")
    from scene_memory.topagent_session import reviewed_session_class

    if not hasattr(reviewed_session_class(), "_preflight"):
        pytest.skip("This host predates automatic fresh observation and review")


def test_native_dexhand_slot_effect_updates_the_next_story_binding(tmp_path, native_story_host):
    # The mirror starts with white on the left. The first move is to the right,
    # then blue must pass to the left of the independently confirmed middle cup.
    rows = _fixtures("02", color="white")[:5]
    host, trace, submitted, _ = drive_story(tmp_path, "02", rows, native_slot=True, pinned=True)
    first, second = submitted
    assert first[1:] == ("dexhand_grasp", dict(object_id="brown-white-2", place="right"))
    assert second[1:] == ("dexhand_grasp", dict(object_id="brown-blue-4", place="left"))
    assert trace[1]["next_skill"] == trace[3]["next_skill"] == "dexhand_grasp"
    assert trace[2]["reason"] == "refresh_table_after_verified_move"
    assert trace[3]["verified_calls"] == [first[0]] and trace[3]["bindings"] == second[2]
    assert host.state["verified_actions"] == [first[0], second[0]]
    assert all(host.state["calls"][cid]["native_return"] for cid, _, _ in submitted)
    proposals = [e["proposal"] for e in host.audit if e.get("stage") == "review_used"]
    first_plan, next_plan = proposals
    assert (first_plan["src"], first_plan["dst"]) == (0, 1)
    assert (next_plan["src"], next_plan["dst"]) == (2, 0)
    first_effect, _ = [e for e in host.audit if e.get("stage") == "confirmed_slots"]
    assert (first_effect["slots"][1]["instance_id"] == next_plan["slot_objects"][1]["instance_id"]
            == "brown-white-instance")


@pytest.mark.parametrize("number,wrong_id", [("04", "home-table"), ("05", "table-1")])
def test_native_accepted_protection_must_identify_the_protected_cup(tmp_path, number, wrong_id, native_story_host):
    host, _, calls, _ = drive_story(tmp_path, number, _fixtures(number), protection_override=wrong_id)
    assert not calls and not host.state["verified_actions"]
    assert not any(call["role"] == "action" for call in host.state["calls"].values())
    if "object_requirements" in host.state:
        assert not host.state["protections"]
        rejection = next(e for e in reversed(host.audit) if e["event"] == "protection_refused")
        assert rejection["object_id"] == wrong_id and rejection["goal_id"] == "protection"
        return
    assert wrong_id in host.state["protections"]["protection"]
    block = next(e for e in reversed(host.audit) if e["event"] == "action_blocked")
    assert block["error"] == "host_protected_cup_identity_conflict"


@pytest.mark.parametrize("number", ["01", "05"])
def test_one_verified_step_cannot_complete_the_story(tmp_path, native_story_host, number):
    from agent_v1.orchestrator import AgentSession

    host, trace, submitted, _ = drive_story(tmp_path, number, _fixtures(number), stop_before=3)
    assert len(submitted) == 1 and len(host.state["verified_actions"]) == 1
    assert trace[-1]["decision"] == "observe"
    if number == "01":
        assert AgentSession._can_finish(host)  # the bound plan alone would be enough
    else:
        assert host._unresolved_protections()  # the shelf view cannot confirm the protected cup
    assert not host._can_finish()
    host.client = client_for(deque([("finish", dict(outcome="success", summary="premature"))]))
    host.run(1)
    blocked = next(e["result"] for e in reversed(host.audit) if e["event"] == "tool_result")
    assert blocked["status"] == "refused" and blocked["error"] == "current_story_completion_required"
    assert host.status == "ready"


def test_preflight_compares_scene_facts_not_pixel_identity():
    from scene_memory.topagent_story import _refresh_matches

    old = dict(_fixtures("05")[0], navigation=None)
    old["data"]["objects"]["white-1"].update(bbox_xyxy=[12, 13, 30, 40], review_ref="first")
    fresh = deepcopy(old)
    fresh["data"]["objects"]["white-1"].update(bbox_xyxy=[13, 13, 31, 40], review_ref="second")
    assert _refresh_matches(old, fresh)
    fresh["data"]["objects"]["white-1"]["color"] = "blue"
    assert not _refresh_matches(old, fresh)


def test_native_preflight_refuses_changed_reviewed_facts(tmp_path, native_story_host):
    def change(_, view):
        view["facts"]["desk"]["cable_in_zone"] = True

    host, _, calls, _ = drive_story(tmp_path, "05", _fixtures("05"), change_preaction=change)
    assert not calls and not host.state["verified_actions"]
    block = next(e for e in reversed(host.audit) if e["event"] == "action_blocked")
    assert block["error"] == "preaction_scene_changed"


def _stretch_04_clock(value):
    """Keep the original chronology while making room for calibrated exposure uncertainty."""
    if isinstance(value, dict):
        return {key: ([t * 1_000_000 for t in item] if key == "interval_ns"
                      else item * 1_000_000 if key.endswith("_ns") and type(item) is int
                      else _stretch_04_clock(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [_stretch_04_clock(item) for item in value]
    return value


@pytest.mark.parametrize("number,skill", [("04", "retrieve_cup"), ("05", "stage_blue")])
def test_native_preflight_accepts_calibrated_exposure_intervals(tmp_path, native_story_host, number, skill):
    rows = _fixtures(number)
    if number == "04":
        rows = _stretch_04_clock(rows)
    host, _, calls, _ = drive_story(tmp_path, number, rows, exposure_error_ns=5_000_000)
    call_id, = [cid for cid, name, _ in calls if name == skill]
    action = host.state["calls"][call_id]
    applied = action["preflight"]["observation_id"]
    obs = next(o for o in host.state["observations"] if o["observation_id"] == applied)
    assert obs["data"]["exposure_error_ns"] == 5_000_000
    assert call_id in host.state["verified_actions"]


def test_native_preflight_refuses_snapshots_without_interval_coverage(tmp_path, native_story_host):
    def shorten(_, review):
        review["facts"]["protection_history"]["interval_ns"][1] = review["exposure_ns"]

    rows = _stretch_04_clock(_fixtures("04"))
    host, _, calls, _ = drive_story(tmp_path, "04", rows, exposure_error_ns=5_000_000,
                                    change_preaction=shorten)
    assert not calls
    assert any(e.get("error") == "preaction_scene_changed" for e in host.audit)


@pytest.mark.parametrize("error", [AttributeError, ValueError])
def test_internal_review_error_pauses_with_source_location(tmp_path, native_story_host, error):
    host, _, _, _ = drive_story(tmp_path, "02", _fixtures("02")[:1])

    def broken(_):
        raise error("unexpected_provider_value")

    report = review_story(host, "02", review_for=broken, receipt_for=lambda *_: None)
    assert report["decision"] == "pause" and report["reason"] == "story_internal_error"
    assert report["error_type"] == error.__name__
    assert report["error_source"].startswith(f"{__name__}:")
    assert "unexpected_provider_value" not in repr(report)


@pytest.mark.parametrize("number,stage,reason", [
    ("03", 5, "pedal_process_unlinked"), ("05", 4, "unlinked_or_invalid_box_process_record"),
])
def test_postaction_process_must_cite_the_new_preflight_observation(tmp_path, number, stage, reason, native_story_host):
    host, _, calls, _ = drive_story(tmp_path, number, _fixtures(number)[:stage], link_effect_to_preaction=False)
    verdict = next(e for e in reversed(host.audit) if e["event"] == "verification")
    assert verdict["reason"] == reason and verdict["verdict"] == "uncertain"
    assert host.state["verified_actions"] == [call[0] for call in calls[:-1]]


def test_native_resume_requires_new_view_and_keeps_verified_calls(tmp_path):
    host, trace, calls, inputs = drive_story(tmp_path, "02", _fixtures("02")[:9])
    assert trace[-1]["decision"] == "wait" and host.status == "paused_missing_evidence"
    host.resume("A fixture occupant left the table.")
    result = review_story(host, "02", **inputs)
    assert result["decision"] == "observe" and result["reason"] == "observe_after_change"
    assert result["confirmed"] == [call[0] for call in calls] and len(calls) == 3


def test_host_stops_after_another_obscured_desk_view(tmp_path):
    from test_topagent_desk_story import NS, _cup_view

    rows = _fixtures("05")[:5]
    again = deepcopy(rows[-1])
    again.update(stage="desk_recheck", seq=6, observation_id="obs-6")
    again.pop("navigation")
    again["data"]["exposure_ns"] = 60 * NS
    again["data"]["objects"] = {}
    _cup_view(again)
    rows.append(again)
    for row in rows[-2:]:
        row["facts"]["desk"]["full_zone_visible"] = False
    host, trace, calls, _ = drive_story(tmp_path, "05", rows)
    assert trace[-2]["decision"] == "observe" and trace[-1]["reason"] == "desk_still_unresolved_after_recheck"
    assert host.status == "paused_missing_evidence"
    assert len(calls) == 2 and host.state["verified_actions"] == [c[0] for c in calls]


def test_missing_follow_on_skill_is_an_integration_gap_not_another_photo(tmp_path):
    rows = _fixtures("05")[:3]  # only the shelf spec is registered
    host, trace, calls, _ = drive_story(tmp_path, "05", rows)
    assert len(calls) == len(host.state["verified_actions"]) == 1
    assert trace[-1]["reason"] == "required_skill_not_registered" and not trace[-1]["next_skill"]
    assert host.status == "paused_missing_evidence"


@pytest.mark.parametrize("problem", ["absent", "left", "no_pedal", "protected", "no_support"])
def test_native_discard_right_checks_the_actual_workstation_roles(tmp_path, problem):
    rows = _fixtures("03", discard="discard_right")
    source = rows[3]["data"]
    evidence = source["disposal"]
    if problem == "absent":
        source.pop("disposal")
    elif problem == "no_support":
        source["objects"][evidence["carton_id"]].pop("on")
    elif problem == "left":
        evidence["side"] = "left"
    elif problem == "no_pedal":
        evidence["foot_pedal"] = False
    else:
        evidence["discardable"] = False
    # Keep the native skill in the registry even though we stop before its call.
    host, trace, calls, _ = drive_story(tmp_path, "03", rows, stop_before=5)
    assert [c[1] for c in calls] == ["put_bowl", "close_drawer"]
    assert trace[-1]["decision"] in ("observe", "pause") and len(host.state["verified_actions"]) == 2


@pytest.mark.parametrize("number,stage", [("03", 7), ("05", 4)])
def test_box_cannot_have_landed_before_navigation_stop(tmp_path, number, stage):
    def late(i, view):
        if i != stage:
            return
        nav = view["navigation"]
        nav["standstill_ns"] += 1_000_000_000
        nav["stop_events"] = _events(nav["navigation_call_id"], nav, navigation=True)

    host, _, calls, _ = drive_story(tmp_path, number, _fixtures(number)[:stage], change=late)
    verdict = next(e for e in reversed(host.audit) if e["event"] == "verification")
    assert verdict["reason"] == "box_arrival_outside_hold_before_contact"
    assert verdict["verdict"] == "failure" and calls[-1][0] not in host.state["verified_actions"]
