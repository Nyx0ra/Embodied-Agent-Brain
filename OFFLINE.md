# 619 五条任务的离线回放

## 无需模型的最小测试

在本仓根目录执行。工具使用合成观察、固定回执和预先指定的动作，覆盖座位与饮水、换桌与收杯、清桌、借杯与倾倒、搬箱与摆杯。输出是离线建议或核验结果，不能直接发送给机器人。

```powershell
python -B -S -m scripts.pack_619_partner --out outputs/demo.zip
Expand-Archive -LiteralPath outputs/demo.zip -DestinationPath outputs/demo
Set-Location outputs/demo
python -B -S -m scene_memory.demo_cli --case 001 --through 0
python -B -S -m scene_memory.demo_cli --check
```

使用新输出目录。独立包解压后直接从上述最后两行开始。每个 inputs/*.jsonl 的首行是起始状态，后续每行是按顺序到达的一个事件。检查时只提供已到达的前缀。不要将 checks/expected.json、案例标签或未来回件传给决策方。可用 --stdin 输入单个 JSON 包，或用 --case 001 --compare 对照从标准输入收到的逐步记录。

## 可选的 V6 宿主

回到源码仓库根目录。上游规划器保留自己的调用号、补看次数、失效及控制交还逻辑。本仓的 EvidenceTaskRun 负责观察与动作效果核验。按 README 安装已有依赖和 primitive_vla 后，在 PowerShell 中把公开 V6 检出加到同一解释器的 PYTHONPATH。

```powershell
git clone https://github.com/StarCo-Lewis/SceneGraph-TaskPlanner-Agent.git ../brain-v6
git -C ../brain-v6 checkout --detach 85e3e602078a6779d785bd8dd86eefca2ec2aeaa
$env:PYTHONPATH = (Resolve-Path ../brain-v6).Path + [IO.Path]::PathSeparator + $env:PYTHONPATH
& $py -B scripts/run_fast_tests.py tests/test_v6_joint.py tests/test_v6_exchange.py -rs
```

- 01 将澄清区域绑定到原暂停，再观察座位和水瓶数量。
- 02 按观察方向区分两桌及四只杯子。等待后先复核演示桌是否保持不变。
- 03 检查关屉、投放、搬箱和回桌。回桌画面须晚于落垫画面。
- 04 核验小桌目标杯的空杯状态，复核取回及倾倒时两只杯子的身份。
- 05 将白杯初始参照与桌面配置绑定。搬箱后重新核对遮挡区、双杯和净空。合成容差只供测试。

要逐步处理一份兼容计划，运行 `python -B -S -m scripts.exchange_619_v6 start --plan plan.json --out outputs/first`。调用方保管 checkpoint.json，以及标准输出中的运行 ID 和最新摘要。只发送当步 request.json，按其中的 reply_schema 返回 protocol、run_id 和 reply。用 `resume --help` 查看恢复参数。未知事实留空或填 null，布尔值不接受数字代替。观察使用递增的 frame_seq 和唯一的图像 frame_id。桌面几何字段采用米和弧度。动作结果不明时仅查询原调用。

### 05 在首次观察时绑定白杯

有固定合成配置时，用 `start --placement-policy policy.json`。也可以启动时省略配置，等收到动作前的有效 `shelf` 回件，再随 `resume --reply incoming.json` 传 `--initial-reference reference.json`。后者单独保存三个对象，不能把几何配置塞进观察的 `facts`。

- `white` 绑定同一次运行的 `run_id`、`task_id`、图像 `frame_ref` 和白杯 `id`。另给测量坐标系 `frame_id`、标定版本、平面位置、朝向和各自误差上界。
- `calibration` 给出从测量平面到桌面坐标系的二维刚体变换。两个坐标系均为右手系。先旋转再平移，平移和转角的误差也计入白杯起点误差。
- `target` 给出同一桌面坐标系内的目标矩形、蓝杯半径、抓取净空、方向要求及白杯允许变化。单位为米和弧度。只有明确轴对称的物体才可免除朝向要求。

完整字段见 [合成配置](tests/test_v6_placement_config.py) 和 [校验函数](scene_memory/v6_placement_config.py)。测量缺失、跨运行、标定冲突或初始误差已超容差时，附带配置的提交会报错并保留原请求。有效配置和剩余误差预算随快照恢复。配置就绪只说明允许进一步核验，仍需后续独立观察。

### 检查历史图像能提供的线索

`python -B -m scripts.check_619_perception_coverage --help` 列出所需的本地 RGB-D 归档、检测缓存、校验摘要和 V6 配对回放报告。工具从两种视图的缓存张量复核候选框，按观察及效果核验请求列出字段。只返回逐帧线索、缺失条件和深度统计。历史图像无法绑定本轮动作，输出的 `facts` 为空，不可用作离线宿主回件。

本库不分发历史场景、原始回件和真实模型输出。依赖指定历史数据包或报告的回放与测试仅适用于已持有相应资料的开发者。可选的本地输入位置为 data/rehearsal.zip 和 data/paired/report.json。没有这些数据仍可运行独立合成测试。

## 从搬箱后的快照继续

V6 宿主依赖见上文。持有同一合成运行计划、搬箱核验后原生快照及动作前白杯配置时，可用新的离线分支生成回桌观察请求。

```powershell
& $py -B -S -m scripts.exchange_619_v6 start --plan plan.json --after-box restore-after-box.json --placement-policy policy.json --out outputs/after-box
```

命令接收搬箱核验完成、发出首次回桌请求之前的原生快照。观察后重建的原生快照仅作对照。出现补看时按新请求的类型和标识提供新帧，即便调用号相同也不能复用原动作回执。运行方可查看 observation_needs.json 中的字段来源、未知项和初始配置需求。中断后仍只查询原调用。

- [双杯身份](scene_memory/v6_cup_binding.py)按桌面版本、实例登记和同帧杯内状态组装字段。由运行方保留最后一次已接纳的绑定。
- [桌面几何](scene_memory/v6_desk_geometry.py)需要独立确认的实例轴线、深度和标定。[回桌证据](scene_memory/v6_desk_return.py)需要控制接收、回桌及停稳各自的来源和同钟时间。
- [恢复对照](scripts/review_619_v6_restore.py)仅适用于已持有指定合成归档和恢复包的开发者。可选测试路径为 data/rehearsal.zip 和 data/restore.zip。没有归档时可直接运行以下合成测试。

```powershell
& $py -B scripts/run_fast_tests.py tests/test_v6_cup_binding.py tests/test_v6_desk_geometry.py tests/test_619_v6_restore.py -rs
```
