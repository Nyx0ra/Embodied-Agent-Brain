"""The partner receives only the checkpoint and the already-seen rows."""
import json

import pytest

from scripts.fixture_619_partner import partner_cases


def _fields(obj):
    if isinstance(obj, dict):
        yield from obj
        for value in obj.values():
            yield from _fields(value)
    if isinstance(obj, list):
        for value in obj:
            yield from _fields(value)


def test_reproducible_branch_isolation_and_no_answer_fields():
    cases = list(partner_cases())
    assert cases == list(partner_cases())
    assert len(cases) == len({c[0] for c in cases}) == len({c[2]["session_id"] for c in cases}) == 34
    assert {kind for name, kind, *_ in cases if name.endswith("_timeout")} == {
        "guest", "transfer", "cleanup", "cup", "desk"}
    forbidden = {"reason", "expected", "skills", "item_ids", "destination_ids", "case", "case_name", "verdict"}
    for _, _, cp, rows, expected in cases:
        assert not forbidden.intersection(_fields([cp, rows]))
        assert len(expected["skills"]) == len(expected["item_ids"])
        for row in rows:
            assert row["synthetic"] is True and row["real_dispatch_authorized"] is False
            assert all(row[key] == cp[key] for key in ("session_id", "task_id", "scene_version", "source"))
    # Branches based on the same upstream input must never share mutable evidence.
    for _, _, cp, rows, _ in cases:
        assert "invalid" not in cp and "invalid" not in rows[0]
        cp["invalid"] = rows[0]["invalid"] = True
    assert "invalid" not in next(partner_cases())[2]


def test_contrasts_differ_only_in_observed_facts_before_the_decision():
    branches = {name: (cp, rows) for name, _, cp, rows, _ in partner_cases()}
    for cp, rows in branches.values():
        del cp["session_id"]
        for row in rows:
            del row["session_id"]
    blue, white = branches["manual_blue"], branches["manual_white"]
    assert {k for k in blue[0] if blue[0][k] != white[0][k]} == {"visible_cups"}
    assert blue[1][:2] == white[1][:2]
    assert branches["placed"][0] == branches["cable_present"][0] == branches["views_exhausted"][0]
    assert branches["same_order"][1][1] == branches["reversed_order"][1][1]


@pytest.mark.parametrize("name,kind,cp,rows,expected", list(partner_cases()))
def test_handwritten_expectations_on_every_received_prefix(name, kind, cp, rows, expected):
    from scene_memory.demo_contract import review_packet

    packet = dict(contract_version="619.offline.v1", kind=kind, checkpoint=cp, rows=[])
    actions, results = [], []
    for index in range(len(rows) + 1):
        packet["rows"] = rows[:index]
        supplied = json.loads(json.dumps(packet, ensure_ascii=False, allow_nan=False))
        result = review_packet(supplied)
        assert supplied == packet
        assert result["real_dispatch_authorized"] is result["physical_result_verified"] is False
        if result["action"] is not None:
            actions.append(result["action"])
        results.append(result)
    assert results[-1]["status"] == expected["status"]
    assert [a["skill"] for a in actions] == expected["skills"]
    assert [a["item_id"] for a in actions] == expected["item_ids"]
    assert [a["destination_id"] for a in actions] == expected["destination_ids"]
    if name.endswith("_timeout"):
        assert rows[-2]["status"] == "timeout"
        assert rows[-1]["related_call_id"] == rows[-2]["call_id"]
        assert all(r["status"] == "paused" and r["action"] is None for r in results[-2:])
    if name == "wait_and_resume":
        waiting = next(r for r in results if r["status"] == "waiting")
        assert waiting["action"] is None
    if name in {"manual_blue", "manual_white"}:
        assert results[1]["action"] is None
        assert results[2]["action"]["skill"] == "pour"


def test_faults_at_every_completed_receipt_in_the_export():
    """Include early and intermediate steps, even on paths that later block."""
    from collections import Counter
    from scene_memory.demo_contract import VERSION, review_packet

    tested = Counter()
    for name, kind, cp, rows, _ in partner_cases():
        for n, row in enumerate(rows):
            event = row.get("event")
            if event not in {"action", "place", "retrieve", "pour"} or row.get("status") != "completed":
                continue
            tested[kind] += 1

            def review(*suffix):
                return review_packet(dict(contract_version=VERSION, kind=kind, checkpoint=cp,
                                          rows=rows[:n] + list(suffix)))

            before = review()
            assert before["decision"] == "propose", (name, n)
            assert review(row) == review(row, row)
            item = "item" if event == "place" else "item_id"
            location = {"place": "zone_id", "retrieve": "from_desk_id",
                        "pour": "receiver_id", "action": "destination_id"}[event]
            for change in ({"receiver_accepted": False}, {"stopped": False}, {"control_released": None},
                           {item: "wrong"}, {location: "wrong"}, {"related_call_id": "wrong"}):
                result = review(dict(row, **change))
                assert result["decision"] in ("pause", "block") and result["action"] is None, (name, n, change)
                assert result["verified_subgoal_ids"] == before["verified_subgoal_ids"]
            assert review(row, dict(row, stopped=False))["decision"] in ("pause", "block")
            timeout = dict(row, status="timeout", stopped=None, receiver_accepted=None, control_released=None)
            for late in ([], [row], rows[n:n+2]):
                result = review(timeout, *late)
                assert result["decision"] == "pause" and result["action"] is None, (name, n, late)
                assert result["pending_call_id"] == row["call_id"]
                assert result["verified_subgoal_ids"] == before["verified_subgoal_ids"]
    assert tested == dict(guest=30, transfer=11, cleanup=18, cup=11, desk=4)
