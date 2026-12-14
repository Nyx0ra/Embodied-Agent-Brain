from copy import deepcopy

import pytest

from scene_memory.v6_cup import review


def _request(call, kind="observe", goal="retrieve", version=0, **fields):
    return dict(event="request", subgoal=goal, scene_version=version,
                request=dict(call_id=call, kind=kind, **fields))


def _observation(call, observed, goal="retrieve", version=0, **request):
    return [_request(call, goal=goal, version=version, fields=list(observed), **request),
            dict(event="observation", subgoal=goal, scene_version=version, observed=observed)]


def _effect(call, action, observed, goal="retrieve", version=1):
    return [_request(call, "verify_effect", goal, version, after_call=action, fields=list(observed)),
            dict(event="observation", subgoal=goal, scene_version=version, observed=observed)]


def _retrieve(target="blue", source="small"):
    return _request("take", "skill_preview", skill="retrieve_cup", target=target,
                    parameters={"source": source})


def _tilt(target="blue", protected="white"):
    return _request("tilt", "skill_preview", "demo", 1, skill="tilt_empty", target=target,
                    parameters={"protected": protected}, after_call="take")


def _search(target="blue", protected="white", **fields):
    return [*_observation("home", {"home_cups": [protected]}),
            *_observation("long", {"long_cups": []}),
            *_observation("small", {"small_cups": [target], "carry_allowed": True, **fields})]


def _return_and_demo(target="blue", empty=True):
    return [*_effect("returned", "take", {"returned_same_cup": True, "used_cup": target, "other_unchanged": True}),
            *_observation("ready", {"home_cups": ["blue", "white"], "cup_empty": empty, "audience_ready": True,
                                     "bowl_ready": True, "other_unchanged": True}, "demo", 1, after_call="take")]


def _statuses(events):
    return {(item["call_id"], item["code"]): item["status"] for item in review(events)}


@pytest.mark.parametrize(("target", "protected"), [("blue", "white"), ("white", "blue")])
def test_departure_memory_survives_identical_return_tables(target, protected):
    rows = [*_search(target, protected), _retrieve(target), *_return_and_demo(target), _tilt(target, protected),
            *_effect("done", "tilt", {"correct_cup": True, "tilted": True, "returned": True,
                                      "used_cup": target, "other_unchanged": True}, "demo", 2)]
    statuses = _statuses(rows)
    assert statuses["home", "departure_memory"] == "supported"
    assert statuses["take", "retrieve_color"] == "supported"
    assert statuses["take", "retrieve_empty_before"] == "unknown"
    assert statuses["take", "retrieve_admission"] == "conflict"
    assert statuses["returned", "return_identity"] == "unknown"
    assert statuses["returned", "retrieve_process"] == "unknown"
    assert statuses["tilt", "pour_precheck"] == "supported"
    assert statuses["tilt", "protect_request"] == "supported"
    assert statuses["tilt", "pour_geometry"] == "unknown"
    assert statuses["done", "pour_effect_label"] == "supported"
    assert statuses["done", "protected_motion"] == "unknown"
    assert statuses["done", "pour_process"] == "unknown"
    assert {key: value for key, value in statuses.items() if key[0] == "take"} == {
        key: value for key, value in _statuses(rows[:7]).items() if key[0] == "take"}


def test_nonempty_after_return_can_stop_but_cannot_excuse_retrieval_or_tilt():
    rows = [*_search(), _retrieve(), *_return_and_demo(empty=False)]
    assert _statuses(rows)["ready", "branch_hold"] == "supported"
    proposed = _statuses([*rows, _tilt()])
    assert ("ready", "branch_hold") not in proposed
    assert proposed["take", "retrieve_empty_before"] == "unknown"
    assert proposed["tilt", "pour_empty_before"] == "conflict"
    assert proposed["tilt", "pour_precheck"] == "conflict"


def test_bowl_staging_requires_fresh_cup_check_and_preserves_return():
    rows = [*_search(cup_empty=True), _retrieve(), *_return_and_demo("blue")]
    rows[-1]["observed"]["bowl_ready"] = False
    rows.append(_request("bowl", "skill_preview", "demo", 1, skill="stage_bowl", target="bowl",
                         parameters={}, after_call="take"))
    rows.extend(_effect("centered", "bowl", {"bowl_ready": True}, "demo", 2))
    tilt = _request("tilt", "skill_preview", "demo", 2, skill="tilt_empty", target="blue",
                    parameters={"protected": "white"}, after_call="bowl")
    assert _statuses([*rows, tilt])["tilt", "pour_precheck"] == "conflict"
    rows.extend(_observation("fresh", {"home_cups": ["blue", "white"], "cup_empty": True,
                                      "audience_ready": True, "bowl_ready": True,
                                      "other_unchanged": True}, "demo", 2, after_call="bowl"))
    result = _statuses([*rows, tilt])
    assert result["bowl", "bowl_stage"] == result["tilt", "pour_precheck"] == "supported"


@pytest.mark.parametrize("long_view", [["blue"], None, "blue", ["blue", "blue"], [False]])
def test_unknown_or_hit_on_long_desk_never_authorizes_small_desk_search(long_view):
    rows = [*_observation("home", {"home_cups": ["white"]}), *_observation("long", {"long_cups": long_view})]
    assert _statuses(rows)["long", "branch_hold"] == "supported"
    if long_view == ["blue"]:
        assert _statuses(rows)["long", "location_report"] == "unknown"
    assert _statuses([*rows, _request("small", fields=["small_cups"])])["small", "search_order"] == "conflict"


def test_booleans_and_fields_cannot_be_forged_or_reused_after_invalidation():
    rows = _search(cup_empty=True)
    assert _statuses([*rows, _retrieve()])["take", "retrieve_admission"] == "supported"
    forged = deepcopy(rows)
    forged[-2]["request"]["fields"].remove("cup_empty")
    forged[-2]["request"]["expected"] = {"cup_empty": True}
    forged[-2]["request"]["final"] = {"cup_empty": True}
    assert _statuses([*forged, _retrieve()])["take", "retrieve_empty_before"] == "unknown"
    assert _statuses([*_search(cup_empty=1), _retrieve()])["take", "retrieve_empty_before"] == "unknown"
    stale = dict(event="invalidate", subgoal="retrieve", scene_version=1, keys=["small_cups"])
    current_request = _retrieve()
    current_request["scene_version"] = 1
    assert _statuses([*rows, stale, current_request])["take", "retrieve_admission"] == "conflict"


def test_wrong_protected_cup_and_wrong_effect_are_independent_conflicts():
    rows = [*_search(), _retrieve(), *_return_and_demo(), _tilt(protected="blue"),
            *_effect("done", "tilt", {"correct_cup": True, "tilted": True, "returned": True,
                                      "used_cup": "white", "other_unchanged": False}, "demo", 2)]
    statuses = _statuses(rows)
    assert statuses["tilt", "protect_request"] == "conflict"
    assert statuses["done", "pour_effect_label"] == "conflict"
    assert statuses["done", "protected_motion"] == "conflict"
