"""Reconstruct the native 007 boundary and compare ten offline branches from the same 006."""
import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from scene_memory.v6_exchange import PROTOCOL, V6Exchange, loads
from scene_memory.v6_joint import EvidenceTaskRun, REVISION
from scene_memory.v6_log import digest, review_snapshot, review_record
from scene_memory.v6_observation import observation_needs
from scripts.check_619_demo_routes import block_network
from scripts.check_619_v6 import ARCHIVE_SHA, _load
from scripts.fixture_619_joint import placement_policy, desk_measurement
from scripts.replay_619_v6_host import _pairs, checkout, host

REVIEW_SHA = "6704bab27286271be65a5fdd462f2c1c5ba6d28e939c06b9531d140dada2511c"
_FOLDER = "data/05_host/A/05/"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _package(data, pin):
    require(sha256(data).hexdigest() == pin, "unexpected archive")
    return ZipFile(BytesIO(data))


def inputs(review, original):
    with _package(review, REVIEW_SHA) as bundle, _package(original, ARCHIVE_SHA) as base:
        names = {"README.md", "plan.json", "restore-after-box.json", "restore-after-007.json"}
        require(sorted(bundle.namelist()) == sorted(names | {"SHA256SUMS.txt"}), "wrong package members")
        lines = bundle.read("SHA256SUMS.txt").decode().splitlines()
        require(sorted(lines) == sorted(sha256(bundle.read(k)).hexdigest() + "  " + k for k in names),
                "incorrect member digest")
        for name in ("plan.json", "restore-after-box.json"):
            require(bundle.read(name) == base.read(_FOLDER + ("" if name == "plan.json" else "logs/") + name),
                    "changed source bytes")
        plan, box, post = [_load(bundle, name + ".json")
                           for name in ("plan", "restore-after-box", "restore-after-007")]
        record = _load(base, _FOLDER + "logs/restore.json")
    return plan, box, post, record


def native(plan, box, post, record):
    review_record("05", plan, record, run_id="original", checkpoint=box)
    for saved, seq in [(box, 6), (post, 7)]:
        review_snapshot("05", plan, saved, run_id="same-prefix")
        state = saved["state"]
        require(state["call_seq"] == seq and state["done"] == ["shelf", "box"]
                and not any(state[k] for k in ("effect", "pending", "terminal"))
                and digest(state["log"]) == digest(record["state"]["log"][:len(state["log"])]),
                "unexpected prefix or outstanding action")
    pairs = list(_pairs(record["state"]["log"]))
    run = host.TaskRun.resume(plan, box)
    request, reply = pairs[6]
    require(digest(run.next()) == digest(request) and request["kind"] == "observe"
            and request["after_call"] == box["state"]["actions_verified"][-1], "unlinked observation")
    run.accept(deepcopy(reply))
    require(digest(run.snapshot()) == digest(post), "reconstructed state differs")
    run = host.TaskRun.resume(plan, post)
    for expected, response in pairs[7:]:
        require(digest(run.next()) == digest(expected), "native continuation diverged")
        run.accept(deepcopy(response))
    require(digest(run.next()) == digest(record["next"]) and digest(run.state) == digest(record["state"]),
            "native final state differs")
    return request, reply, pairs[7][0]


def _cases(after, wrong):
    full = dict(desk_measurement(), box_call_id=after, unit="m", angle_unit="rad")
    yield "原回件", False, {}, "observe", "missing_bound_placement_policy"
    yield "仅配置", True, {}, "observe", "missing_fresh_desk_view"
    yield "仅新观察", False, full, "observe", "missing_bound_placement_policy"
    yield "配置及观察完整", True, full, "skill_preview", "stage_evidence_confirmed"
    for key in ("receiver_accepted", "returned_to_desk", "settled_at_desk"):
        yield key, True, dict(full, **{key: None}), "observe", "missing_box_return_evidence"
    yield "未回桌", True, dict(full, returned_to_desk=False), "paused", "desk_return_conflict"
    yield "线缆占位", True, dict(full, cable_in_zone=True), "paused", "desk_zone_obstructed"
    yield "误关联", True, dict(full, box_call_id=wrong), "paused", "wrong_box_call"


def _guarded(plan, box, original, reply, policy, additions):
    run = EvidenceTaskRun.from_native(plan, box, placement_policy=policy)
    port = V6Exchange(run)
    request = port.next()["request"]
    require(all(request[k] == original[k] for k in ("task_id", "subgoal_id", "call_id", "after_call",
                                                    "scene_version", "kind", "attempt"))
            and set(original["fields"]) <= set(request["fields"])
            and not reply["facts"].keys() & additions.keys(), "changed call or overwrite")
    packet = dict(protocol=PROTOCOL, run_id=port.run_id,
                  reply=dict(reply, facts={**reply["facts"], **additions}))
    port.accept(packet)
    saved = loads(json.dumps(port.checkpoint()))
    port = V6Exchange.resume(plan, saved, run_id=port.run_id, latest_sha256=saved["sha256"])
    decision = port.next()["request"]
    state = port.run.state
    check = state["guard_checks"][-1]
    require(state["done"] == box["state"]["done"] and state["actions_verified"] == box["state"]["actions_verified"]
            and decision["execution_authorized"] is False and check["call_id"] == request["call_id"]
            and check["frame_id"] == reply["frame_id"], "lost progress or unlinked guard")
    return dict(next=decision, check=check, done=state["done"], verified=state["actions_verified"],
                needs=observation_needs(port)), request


def review(plan, box, post, record):
    original, reply, preview = native(plan, box, post, record)
    require(preview["kind"] == "skill_preview" and preview["skill"] == "stage_blue", "wrong baseline")
    wrong = next(r["request"]["call_id"] for r in box["state"]["log"]
                 if r["event"] == "request" and r["request"]["subgoal_id"] == "box"
                 and r["request"]["kind"] == "observe")
    rows = []
    for label, configured, additions, kind, reason in _cases(original["after_call"], wrong):
        row, request = _guarded(plan, box, original, reply, placement_policy() if configured else None, additions)
        decision = row["next"]
        require(decision["kind"] == kind and row["check"]["reason"] == reason
                and (kind == "paused" or decision["call_id"] == preview["call_id"])
                and (kind != "skill_preview" or decision["skill"] == "stage_blue"), "changed branch " + label)
        rows.append(dict(label=label, synthetic_policy=configured, synthetic_additions=additions, **row))
    return dict(synthetic=True, execution_authorized=False, physical_result_verified=False,
                host_revision=REVISION, archive_sha256=ARCHIVE_SHA, review_sha256=REVIEW_SHA,
                native_final_digest=digest(record["state"]), native_next=preview["skill"],
                original=original, expanded=request, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("review", "archive", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    sys.addaudithook(block_network)
    checkout()
    result = review(*inputs(args.review.read_bytes(), args.archive.read_bytes()))
    lines = ["# 05 同次恢复复核", "",
             "计划和搬箱后快照与原归档逐字节一致。007 后快照由原生日志重建并复算一致。"
             "原生续放到终态一致，原 008 是摆杯预览。以下各行从同一搬箱后快照独立开始，"
             "保留上架和搬箱进度，只核对下一步。除原回件外，新增证据均为合成输入。",
             "", "|输入|下一步|判据|", "|---|---|---|"]
    for row in result["cases"]:
        decision = row["next"]
        lines.append(f"|{row['label']}|{decision.get('skill', decision['kind'])}|{row['check']['reason']}|")
    lines += ["", "008 若为补看，原动作回执不能复用。仅离线验证，不证明回桌、停稳或摆杯实际发生。"]
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                          encoding="utf8")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
