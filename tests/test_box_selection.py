"""Candidate pruning and observation-vs-intent routing using the public snapshot."""
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from scene_memory import Fact, SceneMemory
from scene_memory.preplan_clarification import PreplanSession


BLUE, YELLOW = "fixture/frame-1/2", "fixture/frame-1/3"
EMPTY = {"has_items": "false"}


def boxes(blue=(), yellow=()):
    data = json.loads((Path(__file__).parent / "fixtures/scene_memory/snapshot.json").read_text())
    facts = []
    for obj, color, contents in zip(data["objects"][1:3], ["blue", "yellow"], [blue, yellow]):
        obj["label"] = "box"
        for key, value in [("color", color), *(("has_items", v) for v in contents)]:
            facts.append(Fact(str(len(facts)), obj["object_id"], key, value, ("fixture:review",)))
    return SceneMemory.from_snapshot(data, relations=[], facts=facts)


def config(attrs, **kwargs):
    return dict(task_id="move", visit_id="visit", instruction="Inspect the box",
                task={"target_label": "box", "attributes": attrs}, region_id="room-a",
                token_budget=50000, available_skills=("observe",), **kwargs)


def test_mismatch_prunes_only_that_candidate_even_with_another_unknown():
    for other in [(), ("true", "false")]:
        m = boxes(("false",), other)
        v = PreplanSession(m, **config(dict(EMPTY, color="blue"))).view()
        assert v.status == "ready" and v.observation_request is None
        assert json.loads(v.request.context_json)["selected_object_id"] == BLUE


@pytest.mark.parametrize("blue,yellow,ids", [
    (("false",), (), [YELLOW]),
    ((), ("true",), [BLUE]),
    ((), (), [BLUE, YELLOW]),
    (("false",), ("unknown",), [YELLOW]),
    (("false",), ("true", "false"), [YELLOW]),
])
def test_reinspect_only_uncertain_surviving_boxes(blue, yellow, ids):
    m = boxes(blue, yellow)
    cfg = config(EMPTY)
    s = PreplanSession(m, **cfg)
    v = s.view()
    assert v.status == "needs_evidence" and v.request is None
    request = v.observation_request
    assert request.source_digest == v.source_digest and request.round == v.round
    assert request.execution_authorized is False
    assert [(t.object_id, t.fields) for t in request.targets] == [(i, ("has_items",)) for i in ids]
    assert '"false"' not in json.dumps(asdict(request))
    restored = PreplanSession.restore_pending(s.pending_checkpoint(), current_memory=m, expected_round=1, **cfg)
    assert restored.view() == v


def test_both_empty_requires_intent_both_loaded_cannot_be_moved():
    ambiguous = PreplanSession(boxes(("false",), ("false",)), **config(EMPTY)).view()
    assert ambiguous.status == "clarification_required" and ambiguous.observation_request is None
    loaded = PreplanSession(boxes(("true",), ("true",)), **config(EMPTY)).view()
    assert loaded.status == "needs_evidence" and loaded.request is loaded.observation_request is None
    assert json.loads(loaded.current_query_json)["status"] == "target_missing"


def test_confirming_an_unknown_box_cannot_supply_its_contents():
    m = boxes((), ("true",))
    s = PreplanSession(m, **config(EMPTY))
    v = s.view()
    reply = dict(reply_id="r", task_id=v.task_id, visit_id=v.visit_id, round=1,
                 source_digest=v.source_digest, map_version=v.map_version, observation_id=v.observation_id,
                 decision="confirm", target_id=BLUE, raw_text="This box", source_kind="synthetic_fixture",
                 source_ref="fixture:reply")
    updated = s.respond(reply, current_memory=m)
    assert updated.request is None and updated.observation_request.round == 2
    assert updated.observation_request.targets[0].object_id == BLUE
    with pytest.raises(ValueError, match="scene changed"):
        s.respond(reply, current_memory=boxes(("false",), ("true",)))


def test_cli_does_not_prompt_for_unseen_contents(tmp_path):
    from io import StringIO
    from scene_memory.clarify_cli import run_dialogue
    m = boxes(("false",), ())
    files = [tmp_path / name for name in ("snapshot.json", "config.json", "facts.json")]
    for path, data in zip(files, [m.snapshot.model_dump(mode="json"), config(EMPTY),
                                  {"facts": [asdict(f) for f in m.facts]}]):
        path.write_text(json.dumps(data), encoding="utf-8")
    console, stream, out = StringIO(), StringIO("select " + BLUE), tmp_path / "review"
    run_dialogue(*files[:2], out, command_stream=stream, output=console, automated=True, extensions_path=files[2])
    assert stream.tell() == 0 and "澄清问题" not in console.getvalue()
    assert not (out / "planner_request.json").exists()
    assert json.loads((out / "observation_request.json").read_text(encoding="utf-8"))["targets"][0]["object_id"] == YELLOW
