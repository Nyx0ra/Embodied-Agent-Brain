"""Exercise the persistent 619 console with synthetic, independently scripted event sequences."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

from scene_memory.v6_joint import REVISION
from scene_memory.v6_runtime import history, start, submit, status
from scripts.check_619_demo_routes import read_instructions
from scripts.check_619_v6 import ARCHIVE_SHA
from scripts.exchange_619_v6 import _example, _write
from scripts.fixture_619_joint import placement_policy
from scripts.replay_619_v6_host import checkout
from scripts.stress_619_v6 import _CASES

# Fixed test data, never a production navigation goal or an on-device measurement.
_GOAL = dict(x=1.0, y=2.0, yaw=0.1)
_STATION = dict(frame_id="example_map", map_version="synthetic_v1", unit="m", angle_unit="rad")
_PICK = {"place_water", "move_slot", "store_old_cup", "put_bowl", "discard_white_carton",
         "stage_bowl", "tilt_empty", "shelve_bowl", "stage_blue"}
_CARRY = {"move_box": "sample_mat", "retrieve_cup": "sample_home"}


def fixture_feedback(packet):
    """Construct an analytic fixture from the public skill request alone."""
    req = packet["request"]
    if req["kind"] != "skill_preview" or req["execution_authorized"] is not False:
        raise ValueError("expected offline skill preview")
    scope = {k: req[k] for k in ("task_id", "subgoal_id", "call_id", "scene_version", "skill", "target")}
    skill = req["skill"]
    phases, navigation = ["control_accepted"], None
    if skill in _CARRY:
        phases.extend(["grasp", "arrived", "release"])
        station = dict(_STATION, station_id=_CARRY[skill])
        navigation = dict(station, goal=_GOAL.copy(), position_tolerance_m=.05, yaw_tolerance_rad=.1)
    elif skill in _PICK:
        phases.extend(["grasp", "release"])
    elif skill not in {"place_seat", "open_drawer", "close_drawer"}:
        raise ValueError("no synthetic event sequence for skill")
    phases.extend(["skill_result", "StopMove", "BalanceStand", "control_released", "receiver_accepted"])
    records = []
    for n, phase in enumerate(phases):
        t = int(req["call_id"].split(".")[-1]) * 100 + n
        row = dict(scope, run_id=packet["run_id"], kind=phase, verified=True,
                   source_ref=f"fixture-{req['call_id']}-{phase}", interval_s=[t, t+.1], status="completed")
        if phase == "arrived":
            row.update(station, measured=True, final_pose=dict(x=1.01, y=2.02, yaw=.12))
        records.append(row)
    return dict(session="synthetic", clock_id="example_clock", records=records), navigation


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _run(case, folder, instruction, *, lost):
    # Both 05 examples start at the same artificial white measurement.
    policy = placement_policy() if lost else case["placement_policy"]
    state = start(folder, case["plan"], instruction, policy=policy)
    actions, partials = [], 0
    for n, message in enumerate(case["replies"], 1):
        packet, head = state["packet"], state["head"]
        req = packet["request"]
        _check(req == case["requests"][n-1]["request"], "host departed from fixture")
        if req["kind"] != "skill_preview":
            # Bind only these synthetic inputs to the isolated rehearsal.
            inputs = dict(reply=dict(message, run_id=packet["run_id"]))
            _write(folder / f"{n:02}.reply.json", inputs["reply"])
            state = submit(folder, expect=head, **inputs)
            continue
        feedback, nav = fixture_feedback(packet)
        unresolved = message["reply"]["status"] == "unknown"
        _check(unresolved == (lost and req["skill"] == "move_box"), "unexpected lost call")
        if nav:
            _write(folder / f"{n:02}.navigation.json", nav)
        # In the lost case, even a confirmed handoff cannot supply a missing result.
        held = "skill_result" if unresolved else "receiver_accepted"
        partial = dict(feedback, records=[r for r in feedback["records"] if r["kind"] != held])
        _write(folder / f"{n:02}.partial.json", partial)
        state = submit(folder, expect=head, feedback=partial, navigation=nav)
        query = status(folder, expect=state["head"])
        _check(query["packet"]["request"]["kind"] == "query_call"
               and query["packet"]["request"]["call_id"] == req["call_id"]
               and query["feedback"]["missing"] == [held], "unresolved control leaked into next step")
        actions.append(req["skill"])
        partials += 1
        if not unresolved:
            final = dict(feedback, records=[r for r in feedback["records"] if r["kind"] == held])
            _write(folder / f"{n:02}.final.json", final)
            state = submit(folder, feedback=final, expect=query["head"])
            _check(state["packet"]["request"]["kind"] == "verify_effect"
                   and state["packet"]["request"]["after_call"] == req["call_id"],
                   "control feedback bypassed effect verification")
    end = status(folder, expect=state["head"])
    _check(end["packet"]["request"] == case["requests"][-1]["request"], "unexpected terminal request")
    _check(len(end["verified"]) == len(actions)-int(lost), "wrong number of verified effects")
    return dict(actions=actions, pending_checks=partials, verified=end["verified"], head=end["head"],
                kind=end["packet"]["request"]["kind"], steps=end["step"])


def rehearse(archive, html, out):
    checkout()
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("unexpected rehearsal archive")
    commands = read_instructions(html)
    out.mkdir(parents=True, exist_ok=False)
    result = {}
    with ZipFile(BytesIO(raw)) as bundle:
        for task in ("05", "04", "01", "02", "03"):
            for key, scenario, variant in _CASES:
                if key == task:
                    name = f"{task}_{scenario}"
                    example = _example(bundle, task, scenario, variant)
                    result[name] = _run(example, out / name, commands[int(task)-1], lost=scenario == "lost")
    report = dict(cases=result, revision=REVISION, archive_sha256=ARCHIVE_SHA, synthetic=True,
                  execution_authorized=False, physical_result_verified=False)
    _write(out / "report.json", report)
    lines = ["# 619 五链联合演练", "",
             "V6 离线记录与合成补证。每次提交都从本地数据库恢复。技能记录、导航目标、位姿、"
             "阈值、白杯基准均为测试输入，不能带入现场。未调用机器人。", "",
             "|样例|动作预览|未决查询|已核效果|最终请求|进度|", "|---|---|---|---|---|---|"]
    for name, row in result.items():
        lines.append(f"|{name}|{len(row['actions'])}|{row['pending_checks']}|{len(row['verified'])}|"
                     f"{row['kind']}|[记录]({name}/history.json)|")
        _write(out / name / "history.json", history(out / name, expect=row["head"]))
    lines.extend(["", "每次动作先扣留接收方确认，核对只查原调用。补齐确认后必须另取效果帧。"
                  "05_lost 的搬箱例外，保留双边交接但扣留动作终态，最终仍需查询。"
                  "这些分支重复使用合成场景，不能估算真机成功率。"])
    (out / "review.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return report
