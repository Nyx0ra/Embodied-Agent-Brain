"""Replay 619 synthetic evidence through a fresh native service per reading."""

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from scripts.fixture_619_objects import INSTRUCTIONS, cup_history, examples
from scripts.check_619_demo_routes import block_network
from scripts.fixture_619_effects import cup_attempt, desk_attempt
from scripts.fixture_619_guest import guest_cases
from scripts.fixture_619_transfer import transfer_cases
from scripts.fixture_619_cleanup import cleanup_cases


class Reader:
    """Fixed tool reader, never a model or action planner."""
    def __init__(self):
        self.requested = False
        self.received = asyncio.get_running_loop().create_future()

    async def decide(self, context):
        from primitive_vla.planning import Decision
        from scene_memory.task_facts import TOOL

        if not self.requested:
            self.requested = True
            return Decision("call_tool", {"name": TOOL, "arguments": {}})
        self.received.set_result(context.data["last_result"])
        await asyncio.Future()


async def read_once(directory, *, kind=None, checkpoint=None, sid=None, observation=None):
    from scene_memory.host_bridge import build_task_service
    from scene_memory.task_facts import TOOL, TaskFacts

    reader = Reader()
    service = build_task_service(reader, directory)
    try:
        facts = TaskFacts(service.agent)
        if sid is None:
            session = service.agent.create_session(checkpoint["instruction"], "offline", "fixture", (TOOL,))
            facts.bind(session, kind, checkpoint)
        else:
            session = service.agent.load_session(sid)
            facts.observe(session, observation)
        service.resume(session.id)
        result = await asyncio.wait_for(reader.received, 10)
        await service.pause(session.id)
        if result.get("status") != "completed":
            raise ValueError(f"task facts unavailable: {result}")
        return session.id, result["result"]["payload"]
    finally:
        await service.close()


def inputs(archive):
    if archive is None:
        goals = INSTRUCTIONS
        return (*examples(goals[4]), *cup_history(goals[3]))
    with ZipFile(archive) as z:
        def lines(name):
            return [json.loads(line) for line in z.read(name).splitlines()]
        return (json.loads(z.read("checkpoint.json")), lines("observations.jsonl"),
                lines("04_history.jsonl"), json.loads(z.read("04_current.json")))


async def replay_desk(directory, checkpoint, respond):
    """Only ask the offline source for a view when the last tool result requests it."""
    sid, initial = await read_once(directory, kind="desk", checkpoint=checkpoint)
    readings = [initial]
    while readings[-1]["observation_request"] is not None:
        request = readings[-1]["observation_request"]
        observation = respond(request)
        if observation is None:
            break  # No more input. Keep any outstanding request.
        _, updated = await read_once(directory, sid=sid, observation=observation)
        readings.append(updated)
        if updated["remaining_observations"] >= readings[-2]["remaining_observations"]:
            break  # Duplicate or rejected input cannot cause an unbounded retry.
    return sid, readings


async def replay(directory, archive=None):
    desk, views, history, current = inputs(archive)
    if len(views) != 3 or len(history) != 3:
        raise ValueError("expected three alternatives per task")
    cases = []
    for kind, checkpoints, observations in (("desk", [desk] * 3, views), ("cup", history, [current] * 3)):
        for checkpoint, observation in zip(checkpoints, observations):
            # Each alternative gets a separate journal. No case labels enter the host.
            path = directory / str(len(cases))
            path.mkdir()
            if kind == "desk":
                source = iter([observation])
                sid, readings = await replay_desk(path, checkpoint, lambda request: next(source, None))
                if len(readings) != 2:
                    raise ValueError("no request for the newly exposed area")
                initial, restored = readings
            else:
                sid, initial = await read_once(path, kind=kind, checkpoint=checkpoint)
                _, restored = await read_once(path, sid=sid, observation=observation)
            cases.append(dict(kind=kind, session_id=sid, initial=initial, restored=restored))
    return cases


def effect_cases():
    """Alternatives selected by the replay harness, never included in planner inputs."""
    yield "desk", "placed", desk_attempt()
    state, views, events = desk_attempt()
    events[-1]["cups"][1]["xy_m"] = [.35, .23]
    yield "desk", "white_moved", (state, views, events)
    state, views, events = desk_attempt()
    fresh = dict(deepcopy(events[-1]), call_id="o3", seq=8, frame_ref="fixture:remeasured")
    events[-1]["cups"][0]["yaw_rad"] = None
    yield "desk", "remeasured", (state, views, [*events, fresh])
    state, views, events = desk_attempt()
    events[0]["status"] = "timeout"
    yield "desk", "unresolved", (state, views, events[:1])
    state, views, events = desk_attempt()
    del events[-1]["protected_stationary"]
    yield "desk", "endpoints_only", (state, views, events)
    for manual in (False, True):
        for white in (False, True):
            source = "manual" if manual else "retrieved"
            color = "white" if white else "blue"
            yield "cup", f"{source}_{color}", cup_attempt(manual=manual, white=white)
    state, views, events = cup_attempt()
    events[1]["observed"][0]["id"] = "another-blue"
    yield "cup", "identity_changed", (state, views, events[:2])
    state, views, events = cup_attempt(manual=True)
    events[-1]["tilted_item_id"] = "cup-2"
    yield "cup", "wrong_cup_tilted", (state, views, events)
    state, views, (pickup, home, pour, final) = cup_attempt()
    side = deepcopy(home)
    side["observed"][2]["position"] = "side"
    home.update(seq=6, call_id="v2", frame_ref="centered")
    pour.update(seq=7, related_call_id="v2")
    final.update(seq=9, tilt_seq=8)
    yield "cup", "bowl_centered_later", (state, views, [pickup, side, home, pour, final])


def chain_cases():
    for kind, generate in (("guest", guest_cases), ("transfer", transfer_cases), ("cleanup", cleanup_cases)):
        for name, (state, events) in generate():
            yield kind, name, (state, [], events)


async def replay_effects(directory, scenarios=None):
    cases = []
    for kind, name, (state, observations, events) in (effect_cases() if scenarios is None else scenarios):
        path = directory / str(len(cases))
        path.mkdir()
        sid, initial = await read_once(path, kind=kind, checkpoint=state)
        trace = [initial]
        for row in [*observations, *events]:
            # Read the next archived input only after the host has emitted the
            # previous result. Never replay earlier actions on session recovery.
            _, result = await read_once(path, sid=sid, observation=row)
            if result["fact_record_ids"][:-1] != trace[-1]["fact_record_ids"]:
                raise ValueError("evidence changed across service restart")
            trace.append(result)
        cases.append(dict(kind=kind, case=name, session_id=sid, trace=trace))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--archive", type=Path, help="optional 619 synthetic handoff ZIP")
    mode.add_argument("--effects", action="store_true", help="include synthetic actions and post-action views")
    mode.add_argument("--chains", action="store_true", help="replay tasks 01, 02 and 03 with service restarts")
    parser.add_argument("--out", type=Path, help="new directory for native journals and report")
    args = parser.parse_args()

    def run(path):
        if args.chains:
            return replay_effects(path, chain_cases())
        return replay_effects(path) if args.effects else replay(path, args.archive)

    # Windows uses a local socket pair while constructing the event loop.
    with asyncio.Runner() as runner:
        sys.addaudithook(block_network)
        if args.out:
            args.out.mkdir(parents=True)
            cases = runner.run(run(args.out))
            (args.out / "report.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            with TemporaryDirectory() as tmp:
                cases = runner.run(run(Path(tmp)))
    for case in cases:
        if args.effects or args.chains:
            print(case["kind"], case["case"], " -> ".join(row["status"] for row in case["trace"]))
            continue
        result = case["restored"]
        print(case["kind"], case["initial"]["status"], "->", result["status"],
              result["reason"], result["candidate_id"])


if __name__ == "__main__":
    main()
