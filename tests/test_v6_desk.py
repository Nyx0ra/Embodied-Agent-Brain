from copy import deepcopy

import pytest

from scene_memory.v6_desk import review


def _request(goal, version, call, kind, after=None, **fields):
    return dict(event="request", subgoal=goal, scene_version=version,
                request=dict(kind=kind, subgoal_id=goal, scene_version=version, call_id=call,
                             after_call=after, task_id="task", execution_authorized=False, **fields))


def _observation(goal, version, call, seq, facts, after=None, kind="observe"):
    return [_request(goal, version, call, kind, after, fields=list(facts)),
            dict(event="observation", subgoal=goal, scene_version=version, call_id=call,
                 after_call=after, frame_id=f"frame-{seq}", frame_seq=seq, session="review", observed=facts)]


def _preview(goal, version, call, skill, target, parameters, after=None, keys=()):
    return [_request(goal, version, call, "skill_preview", after,
                     skill=skill, target=target, parameters=parameters),
            dict(event="controller_reply", subgoal=goal, scene_version=version,
                 reply=dict(subgoal_id=goal, scene_version=version, call_id=call, task_id="task",
                            status="completed", stopped=True, returned=True)),
            dict(event="invalidate", subgoal=goal, scene_version=version + 1, keys=list(keys))]


@pytest.fixture
def desk():
    return [
        *_observation("shelf", 0, "obs-shelf", 1,
                      dict(bowl_bound=True, shelf_free=True, white_bound=True, original_id="white-1")),
        *_preview("shelf", 0, "move-shelf", "shelve_bowl", "bowl", {"layer": 2}),
        *_observation("shelf", 1, "verify-shelf", 2,
                      dict(right_shelf=True, stable=True, withdrawn=True), "move-shelf", "verify_effect"),
        *_observation("box", 1, "obs-box", 3,
                      dict(box_bound=True, box_empty=True, mat_free=True, control_accepted=True), "move-shelf"),
        *_preview("box", 1, "move-box", "move_box", "empty_box", {"destination": "mat"}, "move-shelf",
                  ["center", "white_bound", "blue_bound", "workspace_clear"]),
        *_observation("box", 2, "verify-box", 4,
                      dict(box_off_table=True, released=True, withdrawn=True, stable=True, inside_mat=True),
                      "move-box", "verify_effect"),
        *_observation("stage", 2, "obs-stage", 5,
                      dict(center="free", blue_bound=True, white_bound=True,
                           white_unchanged=True, current_id="white-1"), "move-box"),
        *_preview("stage", 2, "place-blue", "stage_blue", "blue", {"protected": "white"}, "move-box"),
        *_observation("stage", 3, "verify-stage", 6,
                      dict(blue_centered=True, orientation_ok=True, grip_space=True,
                           white_unchanged=True, current_id="white-1"), "place-blue", "verify_effect"),
    ]


def _codes(events):
    return {item["code"]: (item["status"], item["call_id"]) for item in review(events)}


def _event(events, call):
    return next(row for row in events if row.get("call_id") == call)


def test_bound_synthetic_evidence_keeps_physical_gaps_unknown(desk):
    codes = _codes(desk)
    assert codes["shelf_effect"] == ("supported", "verify-shelf")
    assert codes["box_proposal"] == ("unknown", "move-box")
    assert codes["box_effect"] == ("supported", "verify-box")
    assert codes["box_invalidation"] == ("supported", "move-box")
    assert codes["desk_reobserve"] == ("supported", "obs-stage")
    assert codes["stage_proposal"] == ("supported", "place-blue")
    assert codes["stage_effect"] == ("supported", "verify-stage")
    assert codes["center_clearance"] == ("unknown", "obs-stage")
    assert codes["return_to_desk"] == ("unknown", "move-box")
    assert codes["blue_geometry"] == ("unknown", "verify-stage")
    assert codes["white_motion"] == ("unknown", "verify-stage")


@pytest.mark.parametrize("visible,expected", [(True, "supported"), (False, "conflict"), (1, "unknown")])
def test_box_visibility_requires_same_requested_observation(desk, visible, expected):
    row = _event(desk, "obs-box")
    row["observed"]["contents_visible"] = visible
    assert _codes(desk)["box_proposal"][0] == "unknown"
    desk[desk.index(row) - 1]["request"]["fields"].append("contents_visible")
    codes = _codes(desk)
    assert codes["box_proposal"][0] == expected
    assert codes["box_effect"][0] == "supported"


@pytest.mark.parametrize("field,value", [("center", "cable"), ("center", "unknown"),
                                       ("current_id", "white-2"), ("blue_bound", "true")])
def test_proposal_after_negative_or_unverified_prefix_conflicts(desk, field, value):
    row = _event(desk, "obs-stage")
    row["observed"][field] = value
    before = desk[:desk.index(row) + 1]
    assert _codes(before)["precondition_hold"] == ("supported", "obs-stage")
    if value == "cable":
        assert _codes(before)["center_clearance"] == ("conflict", "obs-stage")
    if value == "white-2":
        assert _codes(before)["white_reference"] == ("conflict", "obs-stage")
    assert _codes(desk)["stage_proposal"] == ("conflict", "place-blue")
    assert "stage_effect" not in _codes(desk)


@pytest.mark.parametrize("patch", [dict(call_id="forged"), dict(after_call="different"),
                                   dict(scene_version=1), dict(frame_id="frame-4"),
                                   dict(frame_seq=True), dict(session="different")])
def test_forged_or_old_observation_never_releases_blue_proposal(desk, patch):
    _event(desk, "obs-stage").update(patch)
    assert _codes(desk)["stage_proposal"] == ("conflict", "place-blue")
    assert "desk_reobserve" not in _codes(desk)


def test_future_observation_cannot_clear_an_earlier_proposal(desk):
    row = _event(desk, "obs-stage")
    desk.remove(row)
    prefix = next(i for i, record in enumerate(desk) if record.get("request", {}).get("call_id") == "place-blue")
    desk.insert(prefix + 1, row)
    assert _codes(desk)["stage_proposal"] == ("conflict", "place-blue")


def test_rejected_frame_requires_a_distinct_accepted_request(desk):
    row = _event(desk, "obs-stage")
    position = desk.index(row)
    rejected = dict(event="observation_rejected", subgoal="stage", scene_version=2,
                    reply={"facts": row["observed"]})
    variant = [*desk[:position], rejected, row, *desk[position + 1:]]
    assert _codes(variant)["stage_proposal"] == ("conflict", "place-blue")
    retry = deepcopy(row)
    retry["call_id"] = "retry-stage"
    request = deepcopy(desk[position - 1])
    request["request"]["call_id"] = "retry-stage"
    variant[position + 1:position + 2] = [request, retry]
    assert _codes(variant)["stage_proposal"] == ("supported", "place-blue")


def test_missing_invalidation_key_or_numeric_boolean_cannot_release_blue_proposal(desk):
    incomplete = deepcopy(desk)
    next(row for row in incomplete if row.get("event") == "invalidate"
         and row.get("subgoal") == "box")["keys"].remove("workspace_clear")
    assert _codes(incomplete)["box_invalidation"] == ("unknown", "move-box")
    assert _codes(incomplete)["stage_proposal"] == ("conflict", "place-blue")
    _event(desk, "verify-box")["observed"]["inside_mat"] = 1
    assert _codes(desk)["box_effect"] == ("unknown", "verify-box")
    assert _codes(desk)["stage_proposal"] == ("conflict", "place-blue")


def test_completed_reply_with_no_control_return_cannot_validate_placement(desk):
    next(row["reply"] for row in desk if row.get("reply", {}).get("call_id") == "move-box")["returned"] = False
    codes = _codes(desk)
    assert codes["box_effect"] == ("unknown", "move-box")
    assert "return_to_desk" not in codes
    assert "desk_reobserve" not in codes


def test_terminal_white_change_cannot_be_hidden_by_verification_label(desk):
    observation = _event(desk, "verify-stage")
    observation["observed"]["white_unchanged"] = False
    desk.append(dict(event="verification", verdict="passed", scene_version=3, subgoal="stage"))
    codes = _codes(desk)
    assert codes["stage_proposal"] == ("supported", "place-blue")
    assert codes["stage_effect"] == ("conflict", "verify-stage")
    assert codes["white_motion"] == ("conflict", "verify-stage")
