"""Exercise the exported adapter without site packages, host paths or a planner."""
import asyncio
import json
import os
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scene_memory.demo_contract import VERSION, review_packet
from scripts.fixture_619_partner import partner_cases
from scripts.pack_619_partner import MODULES, pack
from scripts.replay_619_task_facts import read_once


def _desk():
    _, kind, checkpoint, rows, _ = list(partner_cases())[16]
    assert kind == "desk"
    return dict(contract_version=VERSION, kind=kind, checkpoint=checkpoint, rows=rows[:1])


@pytest.mark.parametrize("change", [
    {"contract_version": "other"}, {"kind": []}, {"kind": "other"}, {"expected": {}},
    {"rows": {}}, {"checkpoint": None},
])
def test_invalid_envelope(change):
    with pytest.raises(ValueError):
        review_packet(dict(_desk(), **change))


@pytest.mark.parametrize("change", [
    {"task_id": "different"}, {"scene_version": "different"}, {"session_id": "different"},
    {"source": "live"}, {"synthetic": 1}, {"real_dispatch_authorized": 0},
    {"seq": float("nan")}, {"call_id": " "},
])
def test_invalid_record(change):
    packet = _desk()
    packet["rows"][0].update(change)
    with pytest.raises(ValueError):
        review_packet(packet)


def test_same_advice_through_native_planner_context_and_stateless_adapter(tmp_path):
    packet = _desk()
    row = packet["rows"].pop()
    sid, initial = asyncio.run(read_once(tmp_path, kind="desk", checkpoint=packet["checkpoint"]))
    assert initial.pop("fact_record_ids")
    assert initial == review_packet(packet)
    with pytest.raises(ValueError, match="session_id"):
        asyncio.run(read_once(tmp_path, sid=sid, observation=dict(row, session_id="different")))
    _, result = asyncio.run(read_once(tmp_path, sid=sid, observation=row))
    assert len(result.pop("fact_record_ids")) == 2
    packet["rows"].extend([row, row])
    assert result == review_packet(packet)
    assert result["based_on_call_id"] == row["call_id"]
    packet["rows"].append(dict(row, seq=row["seq"]+1))
    assert review_packet(packet)["action"] is None


def test_export_is_self_contained_and_does_not_peek(tmp_path):
    path = tmp_path / "partner.zip"
    assert pack(path) == 34
    with pytest.raises(FileExistsError):
        pack(path)
    root = tmp_path / "offline"
    with ZipFile(path) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {
            "README.md", "checks/expected.json",
            *(f"inputs/{n:03}.jsonl" for n in range(1, 35)),
            *(f"scene_memory/{module}.py" for module in MODULES),
        }
        z.extractall(root)

    def run(*args, data=None, code=0):
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP") if k in os.environ}
        result = subprocess.run([sys.executable, "-B", "-S", "-m", "scene_memory.demo_cli", *args],
                                cwd=root, env=env, capture_output=True, input=data, timeout=20)
        assert result.returncode == code, result.stderr
        if code == 2:
            assert not result.stdout
        else:
            return json.loads(result.stdout)

    assert run("--check") == dict(cases=34, mismatched=[], real_dispatch_authorized=False, synthetic=True)
    args = ("--case", "017", "--compare")
    session = _desk()["checkpoint"]["session_id"]
    trace = []
    for i, line in enumerate((root / "inputs/017.jsonl").read_bytes().splitlines()):
        result = run("--case", "017", "--through", str(i))
        trace.append(dict(session_id=session, through=i, decision=result["decision"], action=result["action"]))

    def encode(rows):
        return b"".join(json.dumps(row).encode() + b"\n" for row in rows)

    assert run(*args, data=encode(trace))["mismatched"] is False
    run(*args, data=encode(trace[:1]), code=2)
    run(*args, data=encode([dict(trace[0], session_id="wrong")]), code=2)
    run(*args, data=encode(trace[1:]), code=2)
    run(*args, data=encode(trace + trace), code=2)
    key = root / "checks/expected.json"
    expected = json.loads(key.read_bytes())
    expected["017"]["expected"]["status"] = "incorrect"
    key.write_text(json.dumps(expected), encoding="utf-8")
    assert run("--check", code=1)["mismatched"] == ["017"]
    key.write_bytes(b"unreadable")
    case = root / "inputs/017.jsonl"
    case.write_bytes(b"".join(case.read_bytes().splitlines(keepends=True)[:2]) + b"unreadable")
    trace[1]["action"]["destination_id"] = "wrong"
    mismatch = run(*args, data=encode(trace[:2]) + b"unreadable", code=1)
    assert mismatch["through"] == 1 and mismatch["received"]["action"]["destination_id"] == "wrong"
    assert mismatch["reference"]["action"]["destination_id"] == "zone-1"
    assert run("--case", "017")["decision"] == "observe"
    proposal = run("--case", "017", "--through", "1")
    assert proposal["action"]["skill"] == "place"
    assert run("--stdin", data=json.dumps(_desk(), ensure_ascii=False).encode()) == proposal
    run("--stdin", data=b'{"kind":"desk","kind":"cup"}', code=2)
    run("--case", "017", "--through", "2", code=2)
    run("--case", "017", "--through", "-1", code=2)
