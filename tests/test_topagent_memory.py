from copy import deepcopy
from types import SimpleNamespace

import pytest

from scene_memory.topagent_memory import review_action, review_group


def inventory(ids):
    return dict(objects={i: dict(id=i, noun="water bottle") for i in ids})


def observation(name, seq, data):
    return dict(observation_id=name, scene_version=1, seq=seq, subject="world", data=data)


def session(data, oid="o4", skill="place_water", role="water_id"):
    label = data["objects"][oid]["noun"]
    args = {role: oid, "destination": "seat_side"}
    step = dict(id="s", skill=skill, role="action", state="planned", args=args, call_id=None)
    call = dict(call_id="b", status="ok", skill="bind_object", args=dict(target_label=label),
                scene_version=1)
    result = dict(selected_object_id=oid, status="ready", needs_followup=False,
                  observation_id="now")
    state = dict(run_id="r", task_id="t", steps=[step], calls={"b": call},
                 verified_actions=[], observations=[observation("now", 9, data)])
    view = dict(scene_version=1, status="ready", eligible=["s"], issuer_exclusions=[],
                pending=None, awaiting_verification=[])
    return SimpleNamespace(state=state, view=lambda: view,
                           audit=[dict(event="tool_result", call_id="b", result=dict(data=result))])


GROUP = dict(role="water_id", skill="place_water")


def test_single_candidate_cannot_fill_three_slots_and_goal_is_parameterized():
    one = inventory(["o4"])
    assert review_group(one)["shortfall"] == 2
    assert review_action(session(one), "s", group=GROUP)["decision"] == "needs_distinct_items"
    source = dict(objects=dict(c=dict(noun="cup"), b=dict(noun="bowl"),
                               x=dict(noun="cup", inside="container")))
    result = review_group(source, nouns=["cup", "bowl"], count=2, destination="group_area")
    assert result["candidate_ids"] == ["c", "b"] and result["shortfall"] == 0
    assert result["execution_authorized"] is False
    with pytest.raises(ValueError):
        review_group(dict(one, frames=["F09", "F10"]))
    with pytest.raises(ValueError):
        review_group(one, count=True)


def identity(obs, obj, uid):
    return dict(run_id="r", task_id="t", observation_id=obs, object_id=obj,
                instance_id=uid, verified=True, evidence_ref="association-" + obs)


def progressed(oid="o4"):
    run = session(inventory([oid, "other"]), oid)
    run.state["observations"].insert(0, observation("previous", 1, inventory(["o4"])))
    run.state["verified_actions"].append("a")
    run.state["calls"]["a"] = dict(call_id="a", role="action", skill="place_water",
                                   seq=4, settled_seq=6, scene_version=1,
                                   args=dict(water_id="o4", destination="seat_side"))
    return run


@pytest.mark.parametrize("oid", ["o4", "new"])
def test_only_independent_identity_links_carry_across_frames(oid):
    run = progressed(oid)
    original = deepcopy(run.state)
    links = [identity("previous", "o4", "bottle-1"), identity("now", oid, "bottle-1")]

    def check(associations):
        return review_action(run, "s", group=GROUP, identities=associations)["decision"]

    assert check([]) == "needs_identity"
    assert check(links) == "already_used"
    links[1]["instance_id"] = "bottle-2"
    assert check(links) == "check_task_conditions"
    assert check(links + [identity("now", oid, "other")]) == "needs_identity"
    links[1]["task_id"] = "foreign"
    assert check(links) == "needs_identity"
    assert run.state == original


def test_progress_survives_stale_binding_and_external_changes():
    run = progressed()
    assert review_action(run, "s", invalidated_seq=9)["decision"] == "observe"
    run.state["observations"].append(observation("new", 13, inventory(["o4"])))
    result = review_action(run, "s", group=GROUP)
    assert result["decision"] == "rebind" and result["verified_calls"] == ["a"]
    run.view()["pending"] = {"kind": "unknown_outcome"}
    assert review_action(run, "s", group=GROUP)["decision"] == "resolve_pending"


@pytest.mark.parametrize("attached", [False, True])
def test_conflicted_placements_excluded_before_and_after_host_attachment(attached):
    data = inventory(["o4", "o5", "o6"])
    if attached:
        data["objects"]["o4"]["placement_status"] = "conflict"
    else:
        data["relation_review"] = dict(placement={"o4": "conflict"})
    assert review_group(data)["candidate_ids"] == ["o5", "o6"]
    assert review_action(session(data), "s", group=GROUP)["decision"] == "recheck_placement"


def test_post_action_requires_new_inventory_even_at_constant_scene_version():
    run = progressed()
    run.state["observations"][-1]["seq"] = 5
    result = review_action(run, "s", group=GROUP)
    assert result["decision"] == "observe" and result["verified_calls"] == ["a"]


def test_goal_change_cannot_relabel_verified_placements():
    run = progressed()
    run.state["steps"][0]["args"]["destination"] = "new_area"
    assert review_action(run, "s", group=dict(GROUP, destination="new_area"))["decision"] == "check_destination"
    run.state["steps"][0]["args"]["destination"] = "seat_side"
    run.state["observations"][0]["data"]["objects"]["o4"]["noun"] = "cup"
    result = review_action(run, "s", group=dict(GROUP, count=1),
                           identities=[identity("previous", "o4", "bottle-1")])
    assert result["decision"] == "needs_identity"


def cups(left="c1", right="c2"):
    return dict(cup_area_visibility="full", station_id="brown",
                cup_slots=dict(left=left, right=right),
                objects={i: dict(noun="cup", color=c)
                         for i, c in [(left, "blue"), (right, "white")] if i})


@pytest.mark.parametrize("departure,target,protected", [
    (cups(left=None), "c1", "c2"), (cups(right=None), "c2", "c1")])
def test_same_return_reselects_by_departure_and_preserves_protected_slot(departure, target, protected):
    run = session(cups(), target, "tilt_empty", "cup_id")
    run.state["observations"].insert(0, observation("start", 1, departure))
    result = review_action(run, "s", departure="start")
    assert result["decision"] == "check_task_conditions"
    assert (result["target_id"], result["protected_id"]) == (target, protected)
    assert result["execution_authorized"] is False
    run.state["observations"][-1]["data"]["cup_area_visibility"] = "partial"
    assert review_action(run, "s", departure="start")["decision"] == "recheck_cups"
    run.view()["scene_version"] = 2
    stale = review_action(run, "s", departure="start")
    assert stale["decision"] == "observe" and stale["memory"] == result["memory"]


def test_wrong_cup_and_uncertain_departure_never_pass():
    run = session(cups(), "c1", "tilt_empty", "cup_id")
    run.state["observations"].insert(0, observation("start", 1, cups(right=None)))
    assert review_action(run, "s", departure="start")["decision"] == "rebind_cups"
    run.state["observations"][0]["data"]["cup_area_visibility"] = "partial"
    assert review_action(run, "s", departure="start")["memory"] is None


def test_host_with_separate_cup_slot_observations():
    run = session(cups(), "c1", "tilt_empty", "cup_id")
    run.state["observations"].insert(0, observation("start", 1, cups(left=None)))
    reviews = []
    for obs in run.state["observations"]:
        data = obs["data"]
        link = dict(run_id="r", task_id="t", observation_call_id=obs["observation_id"],
                    image_sha256=str(obs["seq"]) * 64, evidence_ref="frame-" + str(obs["seq"]))
        data.update(link)
        reviews.append(dict(link, observation_id=obs["observation_id"], verified=True,
                            **{k: data.pop(k) for k in ("cup_slots", "cup_area_visibility", "station_id")}))
    assert review_action(run, "s", departure="start")["memory"] is None
    assert review_action(run, "s", departure="start", slot_reviews=reviews)["target_id"] == "c1"
    reviews[-1]["image_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        review_action(run, "s", departure="start", slot_reviews=reviews)
