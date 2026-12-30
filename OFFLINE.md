# 619 五条任务的离线回放

<a id="fixed-cup-review"></a>
## 固定桌单杯与导航交接

按 README 准备基础环境。先运行合成样板、杯身、落区和界面测试。最后一组需要下文的配套宿主、固定选择器及匹配技能源码。源码和原始记录缺失时，涉及它们的测试会跳过。

~~~powershell
python -B scripts/run_fast_tests.py -rs tests/test_cup_sample.py tests/test_cup_perception.py tests/test_cup_placement.py tests/test_cup_viewer.py
python -B scripts/run_fast_tests.py -rs tests/test_cup_autonomy.py tests/test_cup_outcome.py tests/test_cup_arrival.py
~~~

- [固定桌策略](scene_memory/cup_autonomy.py) 的 sample_decision 读取已登记方向的样板，observe_table 核对两次输入，strategy 区分同侧不动、中间移向体验者左侧、条件不足暂停。示例只覆盖登记视角、单个直立浅蓝杯和右手侧抓。方向按体验者所在桌边解释。物体为空仍需独立确认。
- proposal 在当前帧给建议。持稳确认后用新的配对帧和原抓取标识重新计算落区。上一次点位或历史回执不能当作现时依据。界面只确认当前展示的建议，不能从一个窗口迁移批准。
- [到达检查](scene_memory/cup_arrival.py) 和 [终态检查](scene_memory/cup_outcome.py) 分别检查交权后新帧及交还后效果。到达与停稳需要同一个请求的独立证据。效果一致也不能证明全过程持稳或无人干预。
- 有兼容材料时用 `python -B -m scripts.review_619_autocup --window <window> --sample <image>` 查看历史候选。HTML 选项会内嵌输入图片，请只在获准的范围内使用。示例不附现场图片、相机标识或个人记录。
- 配套宿主版本 `1caa5e4` 的 fixed_cup 模块按需连接这些函数。原 continuation 接口和原选择器不变。宿主仓库需要已有访问权限。配对检查使用 BRAIN_619_RELEASE、AGENT_V1_BRAIN_ROOT 和 FIXED_619_STATION_SOURCE。后者应指向含有匹配版本 grasp 与 g1config 的只读源码根。
- scripts/field619 是供审阅的适配、隔离装配和测试代码。打包检查使用 PRIMITIVE_VLA_PARENT 指向含 primitive_vla 的依赖目录。仅在本地使用，生成物可能带有配套宿主代码和受限数据，禁止随本仓发布。示例路径、指令、设备、操作员和诊断地址已替换，不能直接在设备上启动。

## 五链会话与中断恢复

[connect_story](scene_memory/topagent_integration.py) 在已有 TopAgent 宿主中装配单次会话。新建时由宿主提供任务号、故事编号、客户端、限额、原生注册表工厂和本次允许的动作名。恢复时传入同一任务的 `checkpoint`，重建注册表并重新观察。原回执未知时只查询原调用，不能重发。

[StoryEvidence](scene_memory/topagent_evidence.py) 将同次的相机帧、对象清单、独立复核和回执关联起来。每次运行使用独立、私有的证据目录。重开时沿用原目录，通过 `evidence.deliver(session, reply)` 交回原始回执。用 `story_progress(session)` 区分已验证的步骤、待核对的尝试、下一项缺件和剩余预算。进度查询不授权执行。

以下命令使用[合成口令和封闭传输](scripts/review_619_stories.py)，不需要现场归档。宿主相关用例需要先按下文“TopAgent 五链复核”设置配套宿主、固定选择器和技能清单。缺少这些依赖时请核查跳过原因。

~~~powershell
python -B scripts/run_fast_tests.py -rs tests/test_topagent_story_host.py tests/test_topagent_evidence.py tests/test_topagent_integration.py
python -B scripts/run_fast_tests.py -rs tests/test_posnav_review.py tests/test_fixed_transfer.py tests/test_topagent_fixed.py tests/test_topagent_slot_pixel.py
~~~

- 五条脚本分别检查布置、换位、清台、寻杯与复位。受控处理器可以复核顺序和中断恢复。原生处理器在缺少技能、证据或授权时应当停下。两类结果都不能证明实际抓放成功。
- [导航回执](scene_memory/posnav_review.py) 需要同次站位、停稳、交还和新曝光证据。控制命令结束不能单独证明到达。可用 [review_navigation_archive](scripts/review_619_stations.py) 读取自备的 `scene.zip`、`619_go2base.npz`、`controller.log`，用 [review_shelf_archive](scene_memory/field_shared_shelf.py) 比较自备的 `station.json`、`station_sources.json`。历史比较不证明当前部署状态。
- [固定站位适配器](scene_memory/topagent_fixed.py) 将一次原生审批与[一次抓取和一次放置](scene_memory/fixed_transfer.py)关联。操作前各自复核像素，交还后用第三帧复核结果。中断后 `inspect_fixed_host` 只读原件。[槽位复核](scene_memory/topagent_slot_pixel.py) 将三个槽位与原图关联，像素吻合仍需独立的实际终态证据。

## 共享相机与固定站位回件

[验证流程](scene_memory/fixed_trial.py)每次只处理同一任务的一次抓取、一次放置。保留原始 RGB-D、服务帧号、原始标准输出和独立交还记录，按原始时间判断证据是否属于这次调用。调用编号由宿主记录。控制回执不能单独证明物品已移动。

从仓库根目录运行。第一条只检查导入和图像解码器，其余命令只处理已有的本地文件。将 `run` 替换为实际回件目录，输出放在原件以外的新文件中。

~~~bash
python -B -m scripts.field619.check_fixed
python -B -m scripts.review_619_observation --fixed-trial run --output first.json
python -B -m scripts.review_619_observation --fixed-trial run --visual-review visual.json --output reviewed.json
~~~

- 宿主通过 `FixedTrial` 记录 `view1`、抓取调用及回执、`view2`、放置调用及回执、交还、`view3`。同帧像素复核使用 [fixed_selection](scene_memory/fixed_pixel.py)。宿主保留实际调用引用和参数。重复、过期、跨相机、串号或缺少独立持物确认时暂停。
- 首份报告给出 `review_template` 后，将独立核查结果写到单独的 `visual.json`。分别核对抓起、同物、同桌移位、指定落区、稳定和撤手。未知填 `null`。`manual_consistent` 仅表示人工证据一致。检查入口不下发动作，也不放行后续任务。
- 相机读端需要显式传入共享套接字或 CORAL 地址。不要混用服务和设备帧号。公开版省略了站点地址、控制服务、部署补丁及原始回件。`--status` 仅供已确认兼容的工作站使用，依赖 `~/robot` 下匹配的源码、站点通道约定及本机的 `G1_HANDOFF_SESSION`、`G1_PENDING_FILE`，缺失配置时不能确认控制状态。
- 可用 [站位复核](scripts/review_619_stations.py) 分别检查地图、导航回执和操作画面。地图先验不能替代实际停稳或动作后的新观察。

## TopAgent 五链复核

用 [story_registry](scene_memory/topagent_story_host.py) 连接观察、对象绑定、单步检查与效果核验。用 [start_reviewed](scene_memory/topagent_session.py) 保留提交前复核。首次观测、场景变化、证据失效或动作交还后，由宿主重新读取当前建议。未取得独立终态时，动作回执只能用于判断交接进度。

默认使用示例技能名和示例启动路径。现场目录、私有宿主、服务配置、模型响应和现场图像均未随仓库发布。已有对应版本 TopAgent 的开发者可在启动 Python 之前指定本机清单。程序核对五项已发布技能的标识摘要和整数步数。缺项、改名或步数变化会阻止接入。第六项仅为未发布示例。启动路径仍是示例，不能用于下发或证明部署。

先按 [README](README.md) 准备离线依赖。以下 PowerShell 示例假设 TopAgent v1.2.10 及其共享 RGB-D 适配版本独立检出在相邻目录，且已按宿主说明配置固定选择器。保留原有上游依赖路径。

~~~powershell
$hostRoot = (Resolve-Path ../TopAgent).Path
$env:PYTHONPATH = "$hostRoot;$env:PYTHONPATH"
$env:BRAIN_619_RELEASE = (Resolve-Path ../TopAgent/agent_v1/g1_release.json).Path
python -B scripts/run_fast_tests.py tests/test_topagent_story_host.py tests/test_topagent_readonly.py -rs
~~~

未指定清单时，部分宿主测试会使用匹配的示例目录验证回执。现场清单与示例不匹配时，运行代码仍会拒绝预览。独立规则可用下面的命令检查。

```powershell
python -B scripts/run_fast_tests.py tests/test_topagent_desk_story.py tests/test_topagent_guest_story.py tests/test_topagent_table_story.py tests/test_topagent_cleanup_story.py tests/test_topagent_borrow_story.py -rs
```

## 03、05 选箱与搬箱前补看

**宿主先读 `PreplanSession.view().status`。** 底层 `query_context` 的 `ambiguous` 只表示仍有多个候选，直接据此询问用户会漏掉补看分支。只按口令给出的约束筛选。下表假设蓝箱已证实为空，两个箱子的颜色均已确认。

| 口令 | 黄箱状态 | 宿主应做什么 |
| --- | --- | --- |
| 蓝色空箱 | 箱内未知 | `ready`，读取蓝箱的规划请求 |
| 空箱 | 可见积木 | `ready`，读取蓝箱的规划请求 |
| 空箱 | 箱内未知或证据矛盾 | `needs_evidence`，只补看黄箱的 `has_items` |
| 空箱 | 也为空 | `clarification_required`，询问用户选哪只 |

场景查询使用 `{"target_label":"box","attributes":{"has_items":"false"}}`。属性与 Fact 的值都是字符串。只有观察到内容物才写 `"true"`，能看清且确实为空才写 `"false"`，看不到时省略。每个事实绑定实例和证据来源。不要根据目标颜色、用户指认或地图缺项推断箱内状态。

读取 [补看请求](scene_memory/preplan_clarification.py) 的示例见 [选箱测试](tests/test_box_selection.py)。宿主可用 `dataclasses.asdict(state.observation_request)` 取出任务、访问、场景版本、来源摘要和 `targets`。每个目标只列实例 ID 和缺失字段。若状态为 `needs_evidence` 且请求为空，检查 `current_query_json` 的原因，例如没有符合条件的目标，不要盲目重试。

命令行同样会在需要补看时停止，有具体目标时写出 `observation_request.json`。宿主负责取得新观察、核对来源和实例、更新完整场景后重新查询。新场景不能复用旧澄清回复。本组件不会自动调用相机、模型或机器人。

```powershell
python -B -m scene_memory.clarify_cli snapshot.json --request request.json --extensions facts.json --out-dir outputs/box-check
```

**规划选中后仍需检查搬箱条件。** 在下文的 V6 `EvidenceTaskRun` 中，03、05 的搬箱前观察要在同一帧确认同一目标的 `contents_visible` 和 `box_empty`，两者都使用布尔值。不能用规划阶段的 `has_items` 直接填充。已知非空就暂停，视角受阻或证据缺失按现有重试上限补看，耗尽后暂停。旧版 05 回件缺可见性时也要补看。保留目标绑定、地垫、控制交接及各链独立检查，已完成的搬箱步骤不会因补看而重发。

配置好下文的 V6 依赖后可做定向回归。

```powershell
& $py -B scripts/run_fast_tests.py tests/test_box_selection.py tests/test_preplan_clarification.py tests/test_v6_joint.py tests/test_v6_desk.py -rs
```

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
