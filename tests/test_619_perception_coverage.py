"""A cached region can guide an observation without answering the request."""
import pytest

from scripts.check_619_perception_coverage import coverage, demand


def _cases():
    def run(goal):
        return dict(requests=[dict(kind="observe", subgoal_id=goal, fields=["cups", "center"]),
                              dict(kind="verify_effect", subgoal_id=goal, fields=["center", "stable"]),
                              dict(kind="skill_preview", fields=["success"])])
    return [dict(task=f"{i:02}", guarded=run("initial"), variants=dict(retry=run("later")))
            for i in range(1, 6)]


def _source(name, *boxes):
    return dict(scope=f"archived_{name}_candidates", facts={}, physical_result_verified=False,
                execution_authorized=False, summary={},
                frames=[dict(frame_id=name, frame_seq=0, candidates=list(boxes))])


def _cup():
    return dict(label="cup", status="unique", proposal_index=0, candidate_fields={"05": ["cups"]},
                depth={"retained_px": 1})


def test_weak_or_unique_frames_never_answer_a_request():
    first = dict(_cup(), status="ambiguous", depth=None)
    second = dict(first, proposal_index=1)
    result = coverage(demand(_cases()), _source("m3", first, second), _source("household", _cup()))
    row = result["tasks"]["05"]
    assert row["requested"] == 3 and row["by_kind"] == dict(observe=2, verify_effect=2)
    assert {r["kind"] for r in row["fields"]["stable"]["requests"]} == {"verify_effect"}
    assert row["m3"] == dict(fields_with_leads=1, frame_rows=[0], unique_frame_rows=[])
    assert row["reference"]["unique_frame_rows"] == [0]
    assert row["fields"]["center"]["m3"] == []
    field = row["fields"]["cups"]
    assert [r["subgoal_id"] for r in field["requests"]] == ["initial", "later"]
    assert field["status"] == "unknown"
    assert not field["m3"][0]["has_depth"] and field["reference"][0]["has_depth"]
    assert result["tasks"]["04"]["m3"]["fields_with_leads"] == 0
    assert not result["execution_authorized"] and not result["physical_result_verified"]


@pytest.mark.parametrize("change", [dict(facts={"cups": []}), dict(execution_authorized=True),
                                   dict(physical_result_verified=True), dict(scope="archived_m3_candidates")])
def test_no_mixup_or_claims(change):
    with pytest.raises(ValueError, match="unexpected source"):
        coverage(demand(_cases()), _source("m3"), dict(_source("household"), **change))


def test_unknown_field_and_incomplete_requests():
    with pytest.raises(ValueError, match="unrequested lead"):
        coverage(demand(_cases()), _source("m3", dict(_cup(), candidate_fields={"05": ["answer"]})),
                 _source("household"))
    with pytest.raises(ValueError, match="missing observation"):
        demand(_cases()[:-1])
    cases = _cases()
    cases[0]["guarded"]["requests"][0]["fields"] = ["cups", "cups"]
    with pytest.raises(ValueError, match="invalid observation"):
        demand(cases)
