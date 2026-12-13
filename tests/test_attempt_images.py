from dataclasses import replace

import pytest
from primitive_vla.contracts import Domain, Record, ResourceRef

from scene_memory.attempt_images import AttemptPair, UnknownPair, select_attempt_pair


def image_ref(name, **metadata):
    return ResourceRef(id=name, uri="blob:" + name, media_type="image/jpeg",
                       metadata={"camera": "head", "width": 640, "height": 480, **metadata})


def event(seq, domain, name, call, kind, refs=()):
    return Record("session", "task", name, domain, kind, "completed",
                  resource_refs=refs, call_id=call, id=str(seq), timestamp=seq)


@pytest.fixture
def journal():
    return [
        event(1, Domain.EXECUTION, "pick", "act", "tool_started"),
        event(2, Domain.EXECUTION, "pick", "act", "tool_finished",
              (image_ref("pre"), image_ref("post"))),
        event(3, Domain.STATE, "camera.read", "obs", "tool_started"),
        event(4, Domain.STATE, "camera.read", "obs", "tool_finished", (image_ref("latest"),)),
    ]


def aliases(records):
    return {"img_" + ref.id: {"record_id": record.id, "resource_id": ref.id}
            for record in records for ref in record.resource_refs}


def select(records, references=None):
    return select_attempt_pair(records, aliases(records) if references is None else references,
                               call_id="act", before_resource_id="pre", after_resource_id="post",
                               observe_source="camera.read")


def test_provenance_and_decision_cutoff(journal):
    pair = select(journal)
    assert isinstance(pair, AttemptPair)
    assert (pair.before.alias, pair.before.call_id, pair.before.record_id) == ("img_pre", "act", "2")
    assert (pair.terminal.alias, pair.terminal.call_id, pair.terminal.recorded_at) == ("img_latest", "obs", 4)
    assert select(journal[:2], aliases(journal)).terminal.alias == "img_post"


@pytest.mark.parametrize("change", [
    {"source": "unrelated"}, {"domain": Domain.VERIFICATION}, {"status": "failed"},
    {"call_id": "unrelated"},
    {"resource_refs": (image_ref("recalibrated", calibration_revision="other"),)}, {"resource_refs": (image_ref("wrist", camera="wrist"),)},
])
def test_unrelated_observations_do_not_replace_execution_terminal(journal, change):
    journal[-1] = replace(journal[-1], **change)
    assert select(journal).terminal.call_id == "act"


@pytest.mark.parametrize("mutation", ["duplicate_alias", "missing_before", "wrong_record", "missing_camera",
                                       "ambiguous_terminal", "wrong_task", "tied_time", "repeated_finish",
                                       "user_retry", "new_action", "overlap", "aborted"])
def test_uncertain_lineage_fails_closed(journal, mutation):
    refs = aliases(journal)
    if mutation == "duplicate_alias":
        refs["duplicate"] = refs["img_pre"]
    elif mutation == "missing_before":
        del refs["img_pre"]
    elif mutation == "wrong_record":
        refs["img_pre"]["record_id"] = "another_record"
    elif mutation == "missing_camera":
        journal[1] = replace(journal[1], resource_refs=(image_ref("pre", camera=""), image_ref("post")))
    elif mutation == "ambiguous_terminal":
        journal[-1] = replace(journal[-1], resource_refs=(image_ref("latest"), image_ref("extra")))
    elif mutation == "wrong_task":
        journal[-1] = replace(journal[-1], task_id="other")
    elif mutation == "tied_time":
        journal[-1] = replace(journal[-1], timestamp=3)
    elif mutation == "repeated_finish":
        journal.append(replace(journal[-1], id="extra", timestamp=5))
    elif mutation == "user_retry":
        journal.append(event(5, Domain.PLANNING, "user", None, "user_input"))
    elif mutation == "new_action":
        journal.append(event(5, Domain.EXECUTION, "move", "act2", "tool_started"))
    elif mutation == "overlap":
        journal.insert(0, event(0, Domain.EXECUTION, "move", "other", "tool_started"))
    elif mutation == "aborted":
        journal[1] = replace(journal[1], status="cancelled")
    result = select(journal, refs)
    assert isinstance(result, UnknownPair) and result.reason


def test_explicit_role_metadata_is_comparable_for_same_camera_only():
    records = [
        event(1, Domain.EXECUTION, "box", "act", "tool_started"),
        event(
            2, Domain.EXECUTION, "box", "act", "tool_finished",
            (image_ref("pre", role="before"), image_ref("post", role="after")),
        ),
        event(3, Domain.STATE, "camera.read", "obs", "tool_started"),
        event(
            4, Domain.STATE, "camera.read", "obs", "tool_finished",
            (image_ref("latest", role="post_attempt_observe"),),
        ),
    ]
    pair = select(records)
    assert isinstance(pair, AttemptPair)
    assert (pair.before.alias, pair.terminal.alias) == ("img_pre", "img_latest")

    # Different camera with explicit role still rejected as replacement
    records[-1] = event(
        4, Domain.STATE, "camera.read", "obs", "tool_finished",
        (image_ref("wrist_latest", camera="wrist", role="post_attempt_observe"),),
    )
    pair_wrist = select(records)
    assert isinstance(pair_wrist, AttemptPair)
    assert pair_wrist.terminal.alias == "img_post"
