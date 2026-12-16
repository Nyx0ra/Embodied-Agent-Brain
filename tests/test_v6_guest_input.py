"""Synthetic, source-bound task 01 views through the offline V6 host."""
from copy import deepcopy

import pytest

pytest.importorskip("sgtp.v6.long_task.host")

from scene_memory.v6_exchange import V6Exchange, PROTOCOL
from scene_memory.v6_guest_input import accept_guest_view
from scene_memory.v6_joint import EvidenceTaskRun
from scene_memory.v6_log import GOALS
from scene_memory.v6_intake import ingest
from scripts.fixture_619_joint import reply_for


LAYOUT = dict(sofa_id="sofa", desk_id="brown", entry_id="door", screen_ids=["A", "B"],
              seat_slots=["inner", "middle", "outer"], edge_slots=["edge-1", "edge-2", "edge-3"],
              drink_kind="water_bottle")


def start():
    plan = dict(task_id="guests", execution_authorized=False,
                contract=dict(profile="d3-619-rehearsal-v1", people=3, protected=["entry", "brown.center"]),
                nodes=[dict(key=k, skills=list(v), depends_on=None) for k, v in GOALS["01"].items()])
    return V6Exchange(EvidenceTaskRun(plan, "guests"))


def view(port, seats=0, water=0, *, region="zone-C", blocked=False):
    req = port.next()["request"]
    seq = port.run.state["frame_seq"] + 1
    frame = f"station-{seq}"
    values = dict(aisle_clear=True, center_clear=True, last_blocks_water=blocked, water_space_free=True)
    if region:
        values["water_region"] = region
    obs = {k: req[k] for k in ("task_id", "call_id", "subgoal_id", "after_call", "scene_version")}
    obs.update(run_id=port.run_id, frame_id=frame, frame_seq=seq, session="synthetic", usable=True,
               layout=deepcopy(LAYOUT), method="independent_observation", verified=True,
               source_ref="image-" + frame, seats_visible=True, drinks_visible=True,
               conditions=dict(frame_ref=frame, source_ref="path-" + frame, verified=True, values=values))
    item = dict(frame_ref=frame, occluded=False, stable=True, identity_method="physical_marker",
                identity_verified=True)
    obs["chairs"] = [dict(item, id=f"c{i}", identity_ref=f"chair-{i}", color="black", empty=True,
                          wheeled=True, aligned_behind=True, rear_access_clear=True, faces="A",
                          slot=LAYOUT["seat_slots"][i] if i < seats else "staging") for i in range(3)]
    obs["drinks"] = [dict(item, id=f"w{i}", identity_ref=f"water-{i}", upright=True, kind="water_bottle",
                          region_id=region, slot=LAYOUT["edge_slots"][i] if i < water else "supply")
                     for i in range(3)]
    if req["kind"] == "verify_effect":
        prior = port.run.state["guard_config"]["guest_input"]["binding"]
        moved = obs["chairs"][seats-1] if req["subgoal_id"] == "seats" else obs["drinks"][water-1]
        obs["effect"] = dict(verified=True, independent_of_executor=True, hands_clear=True,
                             run_id=port.run_id, task_id=req["task_id"],
                             protected_stationary=True, before=prior["frame_id"], after=frame,
                             action_id=req["after_call"], item_id=moved["id"], destination_id=moved["slot"],
                             source_ref="proof-" + frame)
    return obs


def preview(port, skill):
    req = port.next()["request"]
    assert req["skill"] == skill and req["execution_authorized"] is False
    reply = reply_for(req, dict(status="completed", returned=True, stopped=True), 0)
    port.accept(dict(protocol=PROTOCOL, run_id=port.run_id, reply=reply))


def reopen(port):
    cp = port.checkpoint()
    return V6Exchange.resume(port.run.plan, cp, run_id=port.run_id, latest_sha256=cp["sha256"])


def clarified():
    port = start()
    for n in range(3):
        ingest(port, view=view(port, n, region=None))
        preview(port, "place_seat")
        ingest(port, view=view(port, n+1, region=None))
        port = reopen(port)
    accept_guest_view(port, view(port, 3, region=None))
    assert port.next()["request"]["kind"] == "paused"
    msg = {k: port.run.state[k] for k in ("task_id", "after_call", "frame_id")}
    msg.update(run_id=port.run_id, text="靠窗区")
    assert ingest(port, clarification=msg, regions={"zone-C": ["靠窗区"]})["status"] == "accepted"
    return reopen(port)


def test_clarify_then_three_independent_water_placements():
    port = clarified()
    for n in range(3):
        accept_guest_view(port, view(port, 3, n))
        preview(port, "place_water")
        accept_guest_view(port, view(port, 3, n+1))
        port = reopen(port)
    accept_guest_view(port, view(port, 3, 3))
    assert port.next()["request"]["kind"] == "simulation_complete"


@pytest.mark.parametrize("needs_clarification", [False, True])
def test_defer_last_seat_and_keep_prior_ids(needs_clarification):
    port = start()
    if needs_clarification:
        first = view(port, 2, 2, blocked=True)
        # The two existing bottles have measured positions, but no requested zone yet.
        del first["conditions"]["values"]["water_region"]
        accept_guest_view(port, first)
        assert port.next()["request"]["kind"] == "paused"
        assert port.run.state["after_call"] is None
        msg = dict(run_id=port.run_id, task_id="guests", after_call=None,
                   frame_id=first["frame_id"], text="靠窗区")
        assert ingest(port, clarification=msg, regions={"zone-C": ["靠窗区"]})["status"] == "accepted"
        port = reopen(port)
    accept_guest_view(port, view(port, 2, 2, blocked=True))
    preview(port, "place_water")
    accept_guest_view(port, view(port, 2, 3))
    accept_guest_view(port, view(port, 2, 3))
    preview(port, "place_seat")
    accept_guest_view(port, view(port, 3, 3))
    accept_guest_view(port, view(port, 3, 3))
    assert port.next()["request"]["kind"] == "simulation_complete"


@pytest.mark.parametrize("problem", ["same", "foreign", "slot", "other_kind", "summary", "frame"])
def test_bad_source_or_duplicate_not_consumed(problem):
    port = start()
    obs = view(port, 2)
    if problem == "same":
        obs["chairs"][1]["id"] = "c0"
    if problem == "foreign":
        obs["run_id"] = "other"
    if problem == "slot":
        obs["chairs"][1]["slot"] = "inner"
    if problem == "other_kind":
        obs["drinks"][0]["id"] = "c0"
    if problem == "summary":
        obs["conditions"]["values"]["seated"] = 3
    if problem == "frame":
        obs["chairs"][0]["frame_ref"] = "old"
    before = port.checkpoint()
    with pytest.raises(ValueError):
        accept_guest_view(port, obs)
    assert before == port.checkpoint()


@pytest.mark.parametrize("field", ["occluded", "identity_method", "visibility", "unknown", "incomplete"])
def test_new_observation_requested_before_action(field):
    port = start()
    obs = view(port, 2)
    if field == "occluded":
        obs["chairs"][0]["occluded"] = True
    if field == "identity_method":
        obs["chairs"][0]["identity_method"] = "tracker"
    if field == "visibility":
        obs["seats_visible"] = False
    if field == "unknown":
        obs["chairs"][2].pop("empty")
    if field == "incomplete":
        obs.pop("chairs")
    result = accept_guest_view(port, obs)
    assert "seated" in result["unknown"] or "free_chair" in result["unknown"]
    accept_guest_view(port, view(port, 2))
    preview(port, "place_seat")


@pytest.mark.parametrize("problem", ["omitted", "unverified", "dependent", "hands", "protected"])
def test_incomplete_effect_reobserve_same_action(problem):
    port = start()
    accept_guest_view(port, view(port, 3, 2))
    preview(port, "place_water")
    obs = view(port, 3, 3)
    if problem == "omitted":
        del obs["effect"]
    else:
        key = dict(unverified="verified", dependent="independent_of_executor",
                   hands="hands_clear", protected="protected_stationary")[problem]
        obs["effect"].pop(key)
    result = accept_guest_view(port, obs)
    assert "water_stable" in result["unknown"] and not port.run.state["actions_verified"]
    port = reopen(port)
    fresh = view(port, 3, 3)
    assert fresh["after_call"] == obs["after_call"]
    accept_guest_view(port, fresh)
    assert port.run.state["actions_verified"] == [obs["after_call"]]


@pytest.mark.parametrize("key", ["item_id", "destination_id", "action_id", "before", "after", "run_id", "task_id"])
def test_link_to_actual_source_and_destination(key):
    port = start()
    accept_guest_view(port, view(port, 1))
    preview(port, "place_seat")
    obs = view(port, 2)
    obs["effect"][key] = "other"
    cp = port.checkpoint()
    with pytest.raises(ValueError):
        accept_guest_view(port, obs)
    assert port.checkpoint() == cp


def test_wrong_zone_after_clarification():
    port = clarified()
    accept_guest_view(port, view(port, 3, region="zone-D"))
    assert port.next()["request"]["reason"] == "water_region_mismatch"


def test_wrong_placement_pauses_instead_of_credited_progress():
    port = start()
    accept_guest_view(port, view(port, 3))
    preview(port, "place_water")
    obs = view(port, 3, 1)
    obs["drinks"][0]["region_id"] = "zone-D"
    accept_guest_view(port, obs)
    assert not port.run.state["actions_verified"]
    assert port.next()["request"]["kind"] == "paused"


@pytest.mark.parametrize("problem", ["replacement", "region", "layout", "source", "hands", "protection"])
def test_checkpoint_prevents_silent_changes(problem):
    port = start()
    initial = view(port, 3, 1)
    accept_guest_view(port, initial)
    preview(port, "place_water")
    port = reopen(port)
    obs = view(port, 3, 2)
    if problem == "replacement":
        obs["drinks"][0]["id"] = "different"
    if problem == "region":
        obs["drinks"][0]["region_id"] = "zone-D"
    if problem == "layout":
        obs["layout"]["desk_id"] = "different"
    if problem == "source":
        obs["source_ref"] = initial["source_ref"]
    if problem == "hands":
        obs["effect"]["hands_clear"] = False
    if problem == "protection":
        obs["effect"]["protected_stationary"] = False
    cp = port.checkpoint()
    with pytest.raises(ValueError):
        accept_guest_view(port, obs)
    assert port.checkpoint() == cp


def test_existing_bottle_location_cannot_answer_the_user_question():
    port = start()
    obs = view(port, 3, 1)
    del obs["conditions"]["values"]["water_region"]
    result = accept_guest_view(port, obs)
    assert "water_region" in result["unknown"] and "waters" in result["supplied"]
    assert port.next()["request"]["kind"] == "paused"
