"""Prepare local 619 field checklists and isolated first-request rehearsal materials."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

from scene_memory.v6_exchange import PROTOCOL, V6Exchange
from scene_memory.v6_intake import ingest
from scene_memory.v6_joint import EvidenceTaskRun, REVISION
from scene_memory.v6_log import digest
from scene_memory.v6_preflight import preflight
from scripts.check_619_demo_routes import block_network, read_instructions
from scripts.check_619_v6 import ARCHIVE_SHA, _load
from scripts.exchange_619_v6 import _example, _write
from scripts.replay_619_v6_host import _pairs, checkout


# Bind only the literal commands. No animation steps or answer labels enter the host.
_COMMANDS_SHA = "7e0b9b2d597eae129f9565f2305700aaf57910aba4c46076c7e8d27787cd9b89"
_CASES = {
    "05": ("搬箱与摆杯", "nominal", "supplemented"),
    "04": ("取回借杯与倾倒演示", "nominal", "supplemented"),
    "01": ("摆椅与备水", "nominal", None),
    "02": ("换桌与收杯", "in_use", "cleared"),
    "03": ("会后清桌", "nominal", "returned"),
}

# Owner-only review criteria, never included in a provider request or model prompt.
_CHECKS = {
    "05": (
        ("动作前", "绑定白杯实例、首帧、桌面坐标系、标定版本、白杯位姿及误差。现场另定目标区、抓取净空和姿态容差。"),
        ("过程", "确认碗归架放稳并撤手、箱空和地垫可用。以搬箱调用号关联控制接收、落垫、回桌和停稳时段。"),
        ("通过条件", "停稳后新帧覆盖原遮挡区、线缆和双杯。摆杯后按实测位置复算净空，核实放稳、撤手和白杯全程未动。"),
        ("反例", "漏停稳记录应补看，线缆占位或白杯被挪动应暂停。搬箱回执丢失只能查询原号，不能重发。"),
    ),
    "04": (
        ("动作前", "注册原桌、长桌、小桌与两杯实例。原桌出发帧记录留桌杯，登记保护身份，另存真实标记或独立复核来源。"),
        ("过程", "逐桌查找。取杯前同帧确认小桌目标实例和杯内为空，另核搬运许可。取回时确认用杯和保护杯身份。"),
        ("通过条件", "演示者就位、碗就绪后只用找回的空杯做倾倒动作，再放回。保留受保护杯未动的独立证据。"),
        ("反例", "非空杯或身份冲突不得倾倒。碗未就位时先摆碗，独立核验后再用新帧确认双杯和空杯状态。"),
    ),
    "01": (
        ("动作前", "记录座椅、水瓶、屏幕及槽位实例，区分已摆稳物品与候选物品。核对门口、桌心和最后一椅是否挡住补水路线。"),
        ("过程", "每步关联动作前后帧、物品和目标槽位。缺摆水区域时保留原暂停画面与调用，取得澄清后另拍新帧复核。"),
        ("通过条件", "三席朝向正确，每人一瓶，按实例去重并核实放稳、撤手。桌心和入口保持畅通。"),
        ("反例", "末椅挡路时先安排水。含糊澄清不得释放暂停，澄清后错区或旧瓶换区不得记作完成。"),
    ),
    "02": (
        ("动作前", "两桌各注册蓝白杯实例，核对同一观察方向、地图版本、三槽位以及两桌是否不同。"),
        ("过程", "每次换位保留动作输入帧与独立移动记录。自演示桌就绪帧起连续记录等待期间的移动，补看时沿用同一起点。"),
        ("通过条件", "演示桌按参照顺序摆好且中位空闲。确认长桌无人使用后只收长桌的杯子，核实签到区域可用。"),
        ("反例", "旧桌仍在用时等待。两端画面相同但中间缺记录时不能确认未动。演示杯被挪走又放回也应阻止继续收杯。"),
    ),
    "03": (
        ("动作前", "绑定碗、抽屉、白纸盒、桶、大箱、地垫、遮挡区和桌面设备。搬箱控制接收记录另绑请求、画面、箱子和地垫。"),
        ("过程", "碗放稳且撤手后关屉。按同一时钟核对脚踏、开盖、投放、松踏和闭盖。搬箱需双手全程支撑，放稳再释放和撤手。"),
        ("通过条件", "碗留在关好的抽屉内，纸盒入桶，大箱完整落垫。回桌停稳后取新帧，比对搬箱前设备和原遮挡区。"),
        ("反例", "漏撤手或过程时段重叠应补观察。投放顺序明确反转或设备变化应暂停，落垫画面不能替代回桌检查。"),
    ),
}


def blank_reply(packet):
    """Build a draft from the current public schema only. No automatic pause release."""
    schema = packet.get("reply_schema")
    if schema is None:
        return None
    props = schema["properties"]
    if (packet["protocol"] != PROTOCOL or props["protocol"]["const"] != PROTOCOL
            or props["run_id"]["const"] != packet["run_id"]):
        raise ValueError("foreign reply schema")
    body = props["reply"]["properties"]
    # A query retains the schema of the original observation or control request.
    scope = {"task_id", "subgoal_id", "call_id", "scene_version", "after_call", "session"}
    if packet["request"]["kind"] == "paused":
        scope.add("frame_id")
    reply = {key: spec["const"] if key in scope else None for key, spec in body.items()}
    if "facts" in body:
        reply["facts"] = dict.fromkeys(body["facts"]["properties"])
    return dict(protocol=PROTOCOL, run_id=packet["run_id"], reply=reply)


def _reference_form():
    """Owner fills every identity and measurement for the new shelf image."""
    units = dict(unit="m", angle_unit="rad")
    return dict(
        white=dict(**units, run_id=None, task_id=None, frame_ref=None, id=None, color="white",
                   confirmed=None, frame_id=None, calibration_id=None, xy_m=[None, None], yaw_rad=None,
                   xy_error_m=None, yaw_error_rad=None),
        calibration=dict(**units, calibration_id=None, source_frame_id=None, frame_id=None,
                         direction="source_to_desk", translation_m=[None, None], yaw_rad=None,
                         translation_error_m=None, yaw_error_rad=None),
        target=dict(**units, frame_id=None, zone_bounds_m=[None]*4, blue_radius_m=None, grasp_clearance_m=None,
                    orientation_required=None, target_yaw_rad=None, target_yaw_tolerance_rad=None,
                    white_translation_tolerance_m=None, white_yaw_tolerance_rad=None))


def _first(bundle, task, command):
    name, scenario, variant = _CASES[task]
    case = _example(bundle, task, scenario, variant)
    plan = case["plan"]
    first, sample = case["requests"][0], case["replies"][0]
    run = EvidenceTaskRun(plan, plan["task_id"], placement_policy=case["placement_policy"])
    port = V6Exchange(run, run_id=first["run_id"])
    check = preflight(port, command)
    if port.next() != first or first["request"]["kind"] != "observe":
        raise ValueError("sample is not bound to this first observation")
    checkpoint = port.checkpoint()
    ingest(port, reply=sample)
    if port.next() != case["requests"][1]:
        raise ValueError("sample no longer produces the expected next request")

    source = f"data/05_host/A/{task}/logs/{scenario}.json"
    original = _load(bundle, source)
    raw = next(iter(_pairs(original["state"]["log"])))[1]["facts"]
    current = sample["reply"]["facts"]
    if any(k not in current or digest(current[k]) != digest(value) for k, value in raw.items()):
        raise ValueError("original observations changed")
    info = dict(name=name, source=source, archived_fields=sorted(raw),
                supplemented_fields=sorted(current.keys() - raw.keys()),
                unmeasured_fields=sorted(k for k in first["request"]["fields"] if current.get(k) is None))
    owner = {"plan": plan, "sample.reply": sample, "checkpoint": checkpoint, "preflight": check}
    if case["placement_policy"]:
        owner["placement_policy"] = case["placement_policy"]
        owner["blank.initial-reference"] = _reference_form()
    if task in ("05", "04", "03"):
        owner["blank.navigation"] = dict(station_id=None, frame_id=None, map_version=None, unit="m",
                                         angle_unit="rad", goal=dict(x=None, y=None, yaw=None),
                                         position_tolerance_m=None, yaw_tolerance_rad=None)
    return owner, first, info


def _review(tasks, commands):
    lines = ["# 619 五链现场联调准备", "",
             "本页供运行方使用。按 05、04、01、02、03 逐条核对，现场判据均待验证。"
             "所有 JSON 均为离线接口演练材料，技能只产生预览。", "",
             "## 第一步怎样接", "",
             "1. 在项目根目录使用项目 Python 环境和只读 V6 宿主。"
             "用新目录启动，例如 `python -B -m scripts.run_619 start --task 05 --run <新目录>`。"
             "尖括号替换成实际路径。每次运行只由一人维护检查点和最新摘要。",
             "2. 生成的样例只用于本次演练。新会话读取当次 `request.json`，仅向回件方提供本次请求和对应空表。"
             "运行方保留本页、计划、预检、样例、配置及检查点。不要转交整包、改号复用或直接提交空表。",
             "3. 按请求填入帧号、递增帧序、可用性及本次已核实事实，未知保留 null，明确反证填 false。"
             "观察回件用 `python -B -m scripts.run_619 submit --run <目录> --reply <回件>`。"
             "动作预览单独用 `--feedback`。暂停时按当次格式显式确认操作，不凭空表恢复。",
             "4. 05 在首次放碗前，运行方随首帧回件提供 `--initial-reference <基准文件>`。"
             "白杯测量要填本次运行号、任务号、图像号和实例号。仅经确认轴对称且无朝向要求时，"
             "将 orientation_required 设为 false，另填 axisymmetric 为 true，并移除两项目标角度字段。",
             "5. 搬箱或取杯的到达反馈另附 `--navigation <站位文件>`。运行方提前登记坐标系、地图版本、"
             "目标位姿与容差。到达回件独立给出实测 final_pose，勿从实测结果反推目标。", "",
             "## 每次都要核对", "",
             "- 记录本次运行、任务、子目标、调用号、场景版本与前一动作号。保留原图、测量依据、时钟、来源和失败原因。"
             "不同运行的调用号可能相同。旧帧、旧任务和迟到的其他运行回件不能继续当前调用。",
             "- 导航保留同版地图和实测终点位姿。物理停稳需另核 StopMove 与 BalanceStand。"
             "实际执行时，控制接收、动作终态、控制交还和新画面分别核验。超时只查原调用。",
             "- 动作后旧画面失效。守护条件缺证时保留进度补看，明确冲突时停止推进。"
             "实际成功须有同次独立终态证据。演练中的标识、坐标、阈值和 `synthetic` 会话不得充当现场测量。",
             "- 这里的“原始”仅指 V6 存档中的合成回件。下列字段来源范围仅限第一帧。"
             "预检列出注册接口和缺项，未检查现场服务健康。", ""]
    for task, info in tasks.items():
        root = "owner/" + task
        provider = "provider/" + task
        lines.extend([f"## {task} {info['name']}", "", f"> {commands[task]}", "",
                      f"[首次请求]({provider}/request.json) · [回件空表]({provider}/blank.reply.json) · "
                      f"[内部首帧样例]({root}/sample.reply.json) · [预检]({root}/preflight.json) · "
                      f"[计划]({root}/plan.json)", ""])
        for title, criteria in _CHECKS[task]:
            lines.append(f"- **{title}**　{criteria}")
        lines.append("")
        for title, key in (("原始字段", "archived_fields"), ("合成补充字段", "supplemented_fields"),
                           ("首帧未测或留空", "unmeasured_fields")):
            fields = "、".join(f"`{k}`" for k in info[key])
            lines.append(f"- {title}　" + (fields or "无"))
        if task in ("05", "04", "03"):
            lines.append(f"- [运行方站位空表]({root}/blank.navigation.json)")
        if task == "05":
            lines.append(f"- [运行方初始基准空表]({root}/blank.initial-reference.json) · "
                         f"[测试专用配置]({root}/placement_policy.json) 仅适用于合成演练。")
        if task == "03":
            lines.append("- 首帧尚未放碗。放稳和撤手在关屉前的新帧核验。")
        lines.append("")
    return "\n".join(lines)


def prepare(archive, html, out):
    """Verify all cases before writing. Only the first blank packet is for the provider."""
    checkout()
    raw = archive.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("unexpected rehearsal archive")
    instructions = read_instructions(html)
    if digest(instructions) != _COMMANDS_SHA:
        raise ValueError("expected the five literal third-edition commands")
    commands = {task: instructions[int(task)-1] for task in _CASES}
    with ZipFile(BytesIO(raw)) as bundle:
        cases = {t: _first(bundle, t, command) for t, command in commands.items()}
    tasks = {task: case[2] for task, case in cases.items()}
    report = dict(revision=REVISION, archive_sha256=ARCHIVE_SHA, commands_sha256=_COMMANDS_SHA,
                  synthetic=True, execution_authorized=False, physical_result_verified=False, tasks=tasks)
    out.mkdir(parents=True, exist_ok=False)
    for task, (owner, packet, _) in cases.items():
        internal, public = out / "owner" / task, out / "provider" / task
        internal.mkdir(parents=True)
        public.mkdir(parents=True)
        (internal / "instruction.txt").write_text(commands[task] + "\n", encoding="utf-8")
        for name, data in owner.items():
            _write(internal / (name + ".json"), data)
        _write(public / "request.json", packet)
        _write(public / "blank.reply.json", blank_reply(packet))
    _write(out / "report.json", report)
    (out / "review.md").write_text(_review(tasks, commands), encoding="utf-8")
    return report


if __name__ == "__main__":
    sys.addaudithook(block_network)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "html", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    options = parser.parse_args()
    prepare(options.archive, options.html, options.out)
